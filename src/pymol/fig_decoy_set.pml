# Decoy-set figure, 1GKC. Two panels from ONE camera:
#   panelA.png  the fold and the crystal pose: the answer
#   panelB.png  the same view, cartoon dropped back, decoys added: the field
# Secondary-structure colouring is categorical (helix / sheet / loop) and kept
# muted, so the ligands carry the saturation. No rainbow.
reinitialize
bg_color white
set ray_opaque_background, 1
set orthoscopic, 1
set ray_shadows, 0
set antialias, 2
set valence, 0
set cartoon_fancy_helices, 1
set cartoon_transparency, 0.0

load data/RECEPTOR/1GKC_receptor.pdb, recall
create rec, recall and chain A
delete recall
load /tmp/pm/1GKC_cryst.pdb, cryst
load /tmp/pm/1GKC_d25.pdb, d1
load /tmp/pm/1GKC_d44.pdb, d2
load /tmp/pm/1GKC_d2.pdb,  d3

hide everything
dss rec
show cartoon, rec and polymer
show spheres, rec and resn ZN
set sphere_scale, 0.42, rec and resn ZN

show sticks, cryst
set stick_radius, 0.24, cryst
color 0x1f5fa0, cryst

# ---- camera: centred on the poses, pulled back to hold the whole fold
orient cryst or d1 or d2 or d3
zoom cryst or d1 or d2 or d3, 6
turn x, 10
python
ZOOM_OUT = 2.4
v = list(cmd.get_view())
dist = -v[11]
far = dist * ZOOM_OUT
v[11] = -far
v[15] = max(1.0, far - 90.0)
v[16] = far + 90.0
wide = v
cmd.set_view(wide)
python end

# ---- panel A: pink fold, blue crystal pose
# One hue for the protein so it reads as a single object, with helices and
# sheets a shade deeper than the loops for depth. Pink against the blue
# ligand is a strong, colour-blind-safe pair.
color 0xe79cb1, rec and polymer
color 0xdb8098, rec and (ss H or ss S)
color 0xb0778a, rec and resn ZN
ray 950, 870
png /tmp/pm/panelA.png, dpi=300

# ---- panel B: fold drops back to neutral, decoys arrive
color 0xededed, rec and polymer
color 0xc5c5c5, rec and resn ZN
show sticks, d1 or d2 or d3
set stick_radius, 0.19, d1 or d2 or d3
color 0xfdae6b, d1
color 0xe6550d, d2
color 0x8c2d04, d3
python
cmd.set_view(wide)
python end
ray 950, 870
png /tmp/pm/panelB.png, dpi=300
