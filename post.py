import glob
import numpy as np
import matplotlib.pyplot as plt
import openmc

def latest_statepoint():
    sps = sorted(glob.glob("statepoint.*.h5"))
    if not sps:
        raise FileNotFoundError("No statepoint.*.h5 found. Run: openmc | tee run.log")
    return sps[-1]

def pick_flux_mesh_tally(sp: openmc.StatePoint):
    # Pick first tally that has flux score and MeshFilter
    for _, t in sp.tallies.items():
        has_flux = "flux" in t.scores
        has_mesh = any(isinstance(f, openmc.MeshFilter) for f in t.filters)
        if has_flux and has_mesh:
            return t
    raise LookupError("No tally found with score='flux' and a MeshFilter.")

def infer_dims_and_groups(tally, vals):
    mf = next(f for f in tally.filters if isinstance(f, openmc.MeshFilter))
    dims = mf.mesh.dimension
    if len(dims) == 2:
        nx, ny = dims
        nz = 1
    else:
        nx, ny, nz = dims

    den = nx * ny * nz
    G = vals.size // den
    if vals.size != den * G:
        raise ValueError(f"Cannot reshape: vals.size={vals.size}, nx*ny*nz={den}")
    return nx, ny, nz, G, mf

def energy_weights(tally, G):
    # Smooth proxy weights: slightly emphasize higher energies
    try:
        ef = next(f for f in tally.filters if isinstance(f, openmc.EnergyFilter))
        E = np.array(ef.bins)
        if len(E) - 1 == G:
            E_mid = np.sqrt(E[:-1] * E[1:])
            w = (E_mid / E_mid.min()) ** 0.25
            w = w / w.max()
            return w, E
    except StopIteration:
        pass
    # Fallback: uniform weights
    return np.ones(G), None

def save_csv_png(field2d, csv_name, png_name, title, cbar_label):
    np.savetxt(csv_name, field2d, delimiter=",")
    plt.figure()
    plt.imshow(field2d.T, origin="lower")
    plt.colorbar(label=cbar_label)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(png_name, dpi=200)
    plt.close()

def main():
    sp_path = latest_statepoint()
    sp = openmc.StatePoint(sp_path)

    t = pick_flux_mesh_tally(sp)
    print(f"Using tally: name='{t.name}' id={t.id} scores={t.scores}")
    print("Filters:", [type(f).__name__ for f in t.filters])

    vals = t.get_values(scores=["flux"], value="mean").squeeze()
    nx, ny, nz, G, mf = infer_dims_and_groups(t, vals)

    arr = vals.reshape((nx, ny, nz, G))
    print(f"Mesh dims: nx={nx}, ny={ny}, nz={nz}, energy_groups(G)={G}")

    # Total flux (sum over energy groups)
    flux_total_3d = arr.sum(axis=3)  # (nx,ny,nz)
    np.save("flux_total_3d.npy", flux_total_3d)

    # Dose proxy (energy-weighted if EnergyFilter exists)
    w, E = energy_weights(t, G)
    dose_proxy_3d = (arr * w[None, None, None, :]).sum(axis=3)
    np.save("dose_proxy_3d.npy", dose_proxy_3d)

    # Mid-plane slice for csv/png
    mid_z = nz // 2
    flux_slice = flux_total_3d[:, :, mid_z]
    dose_slice = dose_proxy_3d[:, :, mid_z]

    save_csv_png(
        flux_slice,
        "flux_total.csv",
        "flux_total.png",
        f"Total Neutron Flux (mid-plane)\nfrom {sp_path}",
        "Total Flux (a.u.)"
    )

    save_csv_png(
        dose_slice,
        "dose_proxy.csv",
        "dose_proxy.png",
        f"Dose Proxy (mid-plane)\nfrom {sp_path}",
        "Dose Proxy (a.u.)"
    )

    # Save mesh placement metadata (useful later for ROS/world coordinates)
    ll = np.array(mf.mesh.lower_left)
    ur = np.array(mf.mesh.upper_right)
    res = (ur - ll) / np.array([nx, ny, nz])
    np.savez("mesh_meta.npz", lower_left=ll, upper_right=ur, resolution_cm=res, nx=nx, ny=ny, nz=nz)

    print("Wrote:")
    print("  flux_total.csv, flux_total.png, flux_total_3d.npy")
    print("  dose_proxy.csv, dose_proxy.png, dose_proxy_3d.npy")
    print("  mesh_meta.npz")
    if E is not None:
        print("Energy bins (eV):", E)
        print("Dose proxy weights:", w)

if __name__ == "__main__":
    main()
