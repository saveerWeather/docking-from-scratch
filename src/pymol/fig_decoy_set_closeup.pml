reinitialize
bg_color white
set ray_opaque_background, 1
set orthoscopic, 1
set ray_shadows, 0
set antialias, 2
set valence, 0
set transparency, 0.35
set surface_quality, 1
set two_sided_lighting, 1
set backface_cull, 0

load data/RECEPTOR/1GKC_receptor.pdb, recall
create rec, recall and chain A
delete recall
load /tmp/pm/1GKC_cryst.pdb, cryst
load /tmp/pm/1GKC_d25.pdb, d1
load /tmp/pm/1GKC_d44.pdb, d2
load /tmp/pm/1GKC_d2.pdb,  d3

hide everything
show surface, rec and polymer
color grey80, rec
show spheres, rec and resn ZN
color grey40, rec and resn ZN
set sphere_scale, 0.45, rec and resn ZN

# decoys: light to dark by RMSD, so three poses read as three poses
show sticks, d1 or d2 or d3
set stick_radius, 0.16, d1 or d2 or d3
# one hue, light to dark by RMSD: a magnitude, so a sequential ramp.
# orange against a grey surface and a blue crystal pose is the safe pair
# for colour-vision deficiency.
color 0xfdae6b, d1
color 0xe6550d, d2
color 0x8c2d04, d3

show sticks, cryst
set stick_radius, 0.24, cryst
color 0x2b6cb0, cryst

orient cryst or d1 or d2 or d3
zoom cryst or d1 or d2 or d3, 6
turn x, 10
ray 1100, 950
png /tmp/pm/closeup.png, dpi=300
