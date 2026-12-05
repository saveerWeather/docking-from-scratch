reinitialize
bg_color white
set ray_opaque_background, 1
set orthoscopic, 1
set ray_shadows, 0
set antialias, 2
set valence, 0
set surface_quality, 1

load data/RECEPTOR/1GKC_receptor.pdb, recall
create rec, recall and chain A
delete recall
load /tmp/pm/1GKC_cryst.pdb, cryst
load /tmp/pm/1GKC_d25.pdb, d1
load /tmp/pm/1GKC_d44.pdb, d2
load /tmp/pm/1GKC_d2.pdb,  d3

hide everything
show surface, rec and polymer
color grey88, rec
show spheres, rec and resn ZN
color grey40, rec and resn ZN
set sphere_scale, 0.6, rec and resn ZN

# Point the camera along the protein-centre -> ligand-centre vector, so the
# binding site faces the viewer instead of whichever face orient happens to
# pick. Computed, not dialled in by hand.
python
import numpy as np
prot = np.array(cmd.centerofmass("rec and polymer"))
lig  = np.array(cmd.centerofmass("cryst"))
z = lig - prot
z = z / np.linalg.norm(z)
up = np.array([0.0, 0.0, 1.0])
if abs(float(np.dot(up, z))) > 0.9:
    up = np.array([0.0, 1.0, 0.0])
x = np.cross(up, z); x = x / np.linalg.norm(x)
y = np.cross(z, x)
R = [float(v) for v in (*x, *y, *z)]
v = list(cmd.get_view())
cmd.set_view(R + v[9:])
python end
zoom rec and polymer, 3

# lock the camera so both passes share it exactly
python
view_matrix = cmd.get_view()
python end

# pass 1: the protein as the reader sees it
show sticks, cryst
color 0x2b6cb0, cryst
set stick_radius, 0.30, cryst
ray 900, 900
png /tmp/pm/ov_main.png, dpi=300

# pass 2: ONLY the poses, same camera -- used to locate the inset box in pixels
hide everything
show sticks, cryst or d1 or d2 or d3
color black, cryst or d1 or d2 or d3
set stick_radius, 0.30
python
cmd.set_view(view_matrix)
python end
ray 900, 900
png /tmp/pm/ov_marker.png, dpi=300
