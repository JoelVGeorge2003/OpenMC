import openmc
import numpy as np

# Dimensions (cm)
FT_TO_CM = 30.48
H_WATER = 14.0 * FT_TO_CM          # 14 ft water column
z_vmin, z_vmax = -H_WATER/2, H_WATER/2

H_CORE = 350.0                      # active core height (generic)
z_cmin, z_cmax = -H_CORE/2, H_CORE/2

# Assembly + core sizing (generic)
PIN_PITCH = 1.26                    # cm
N_PINS = 11                         # 11x11
ASM_PITCH = N_PINS * PIN_PITCH      # assembly width
CORE_N_ASM = 7                      # 7x7 assemblies in square, clipped by a circle

# Radii (cm) for vessel-like layout (generic)
r_core = 0.95 * (CORE_N_ASM * ASM_PITCH) / 2.0   # clip square lattice into a circular-ish core
r_barrel_in = r_core + 15.0
r_barrel_out = r_barrel_in + 5.0
r_vessel_in = r_barrel_out + 25.0
r_vessel_out = r_vessel_in + 12.0

# Materials
fuel = openmc.Material(name="UO2", temperature=900)
fuel.set_density("g/cm3", 10.4)
fuel.add_element("U", 1.0, enrichment=3.5)
fuel.add_element("O", 2.0)

water = openmc.Material(name="H2O", temperature=560)
water.set_density("g/cm3", 1.0)
water.add_nuclide("H1", 2.0)
water.add_nuclide("O16", 1.0)
water.add_s_alpha_beta("c_H_in_H2O")

steel = openmc.Material(name="Steel", temperature=294)
steel.set_density("g/cm3", 7.8)
steel.add_element("Fe", 0.98)
steel.add_element("C", 0.02)

clad = openmc.Material(name="Zircaloy", temperature=294)
clad.set_density("g/cm3", 6.55)
clad.add_element("Zr", 1.0)

openmc.Materials([fuel, water, steel, clad]).export_to_xml()

# =========================
# Pin cell: fuel + clad in water
# =========================
r_fuel = openmc.ZCylinder(r=0.41)
r_clad = openmc.ZCylinder(r=0.48)

fuel_cell = openmc.Cell(name="fuel", fill=fuel, region=-r_fuel)
clad_cell = openmc.Cell(name="clad", fill=clad, region=+r_fuel & -r_clad)
mod_cell  = openmc.Cell(name="coolant", fill=water, region=+r_clad)

pin_u = openmc.Universe(cells=[fuel_cell, clad_cell, mod_cell])

# Water-only position (for non-fuel locations)
water_only_u = openmc.Universe(cells=[openmc.Cell(fill=water)])


# 11x11 assembly with 112 fuel pins
# 121 positions - 9 water positions = 112 fuel pins
# Generic 3x3 water block at center

water_positions = set()
for i in [N_PINS//2 - 1, N_PINS//2, N_PINS//2 + 1]:
    for j in [N_PINS//2 - 1, N_PINS//2, N_PINS//2 + 1]:
        water_positions.add((i, j))

asm_lat = openmc.RectLattice(name="assembly_11x11_112fuel")
asm_lat.pitch = (PIN_PITCH, PIN_PITCH)
asm_lat.lower_left = (-N_PINS*PIN_PITCH/2, -N_PINS*PIN_PITCH/2)

unis = []
for i in range(N_PINS):
    row = []
    for j in range(N_PINS):
        row.append(water_only_u if (i, j) in water_positions else pin_u)
    unis.append(row)

asm_lat.universes = unis
asm_lat.outer = openmc.Universe(cells=[openmc.Cell(fill=water)])

# Assembly universe bounded by its square (so it tiles cleanly)
axmin = openmc.XPlane(x0=-ASM_PITCH/2)
axmax = openmc.XPlane(x0= ASM_PITCH/2)
aymin = openmc.YPlane(y0=-ASM_PITCH/2)
aymax = openmc.YPlane(y0= ASM_PITCH/2)
czmin = openmc.ZPlane(z0=z_cmin)
czmax = openmc.ZPlane(z0=z_cmax)

asm_region = +axmin & -axmax & +aymin & -aymax & +czmin & -czmax
asm_cell = openmc.Cell(name="assembly_cell", fill=asm_lat, region=asm_region)
assembly_u = openmc.Universe(cells=[asm_cell])

# Core lattice
core_lat = openmc.RectLattice(name="core_assemblies")
core_lat.pitch = (ASM_PITCH, ASM_PITCH)
core_lat.lower_left = (-CORE_N_ASM*ASM_PITCH/2, -CORE_N_ASM*ASM_PITCH/2)
core_lat.universes = [[assembly_u for _ in range(CORE_N_ASM)] for _ in range(CORE_N_ASM)]
core_lat.outer = openmc.Universe(cells=[openmc.Cell(fill=water)])

core_cyl = openmc.ZCylinder(r=r_core)

core_active_cell = openmc.Cell(
    name="core_active",
    fill=core_lat,
    region=-core_cyl & +czmin & -czmax
)

# Water above/below active core inside core cylinder
vzmin = openmc.ZPlane(z0=z_vmin)
vzmax = openmc.ZPlane(z0=z_vmax)

core_topbot_water = openmc.Cell(
    name="core_topbot_water",
    fill=water,
    region=-core_cyl & ((+vzmin & -czmin) | (+czmax & -vzmax))
)

# Barrel + annulus + vessel 
barrel_in  = openmc.ZCylinder(r=r_barrel_in)
barrel_out = openmc.ZCylinder(r=r_barrel_out)
vessel_in  = openmc.ZCylinder(r=r_vessel_in)
vessel_out = openmc.ZCylinder(r=r_vessel_out, boundary_type="vacuum")

inner_annulus_water = openmc.Cell(
    name="inner_annulus_water",
    fill=water,
    region=+core_cyl & -barrel_in & +vzmin & -vzmax
)

barrel_cell = openmc.Cell(
    name="core_barrel",
    fill=steel,
    region=+barrel_in & -barrel_out & +vzmin & -vzmax
)

downcomer_water = openmc.Cell(
    name="downcomer_water",
    fill=water,
    region=+barrel_out & -vessel_in & +vzmin & -vzmax
)

vessel_cell = openmc.Cell(
    name="vessel_wall",
    fill=steel,
    region=+vessel_in & -vessel_out & +vzmin & -vzmax
)

# Root universe
root = openmc.Universe(cells=[
    core_active_cell,
    core_topbot_water,
    inner_annulus_water,
    barrel_cell,
    downcomer_water,
    vessel_cell
])

openmc.Geometry(root).export_to_xml()

# Settings
settings = openmc.Settings()
settings.run_mode = "eigenvalue"
settings.batches = 80
settings.inactive = 20
settings.particles = 20000
settings.source = openmc.Source(space=openmc.stats.Point((0.0, 0.0, 0.0)))

# Required if you ever set temps != 294K with a 294K-only library
settings.temperature = {"method": "nearest", "tolerance": 1000.0}

settings.export_to_xml()

# 3D voxel mesh tally + energy bins (for dose proxy)

mesh = openmc.RegularMesh()
mesh.dimension = [140, 140, 120]  # Nx, Ny, Nz (tune for runtime vs resolution)
mesh.lower_left = [-r_vessel_in, -r_vessel_in, z_vmin]
mesh.upper_right = [ r_vessel_in,  r_vessel_in, z_vmax]

mesh_filter = openmc.MeshFilter(mesh)

energy_bins = [1e-9, 1e-6, 1e-3, 1.0, 1e3, 1e5, 1e6, 1e7, 2e7]  # eV
energy_filter = openmc.EnergyFilter(energy_bins)

tally = openmc.Tally(name="flux_xyz_vox_E")
tally.filters = [mesh_filter, energy_filter]
tally.scores = ["flux"]

openmc.Tallies([tally]).export_to_xml()

# Geometry/material plot (XY)

p = openmc.Plot()
p.filename = "vessel_core_xy"
p.basis = "xy"
p.origin = (0.0, 0.0, 0.0)
p.width = (2*r_vessel_out, 2*r_vessel_out)
p.pixels = (1200, 1200)
p.color_by = "material"
openmc.Plots([p]).export_to_xml()

print("Wrote cylindrical vessel/core model + 3D energy-binned voxel tally.")
print(f"Core radius ~ {r_core:.1f} cm, vessel inner radius ~ {r_vessel_in:.1f} cm, water height = {H_WATER:.2f} cm")
