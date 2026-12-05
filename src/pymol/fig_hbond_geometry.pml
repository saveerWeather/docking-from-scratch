reinitialize
bg_color white
set ray_opaque_background, 1
set orthoscopic, 1
set ray_shadows, 0
set antialias, 2
set valence, 0
set dash_gap, 0.30
set dash_width, 3.0
set dash_radius, 0.035
set label_size, 22
set label_color, black
set label_font_id, 7

load data/RECEPTOR/1S19_receptor.pdb, rec
load /tmp/pm/1S19_pose54.pdb, pose

hide everything
# the donor residue only, with its hydrogen made explicit
create his, rec and resi 397
h_add his and name NE2
show sticks, his
color grey70, his and elem C
color 0x2b6cb0, his and elem N
color 0xc0504d, his and elem O
color grey85, his and elem H
set stick_radius, 0.11, his

# the ligand, with the acceptor that collects the credit
show sticks, pose
color 0x8064a2, pose and elem C
color 0xc0504d, pose and elem O
color 0x2b6cb0, pose and elem N
set stick_radius, 0.11, pose

distance contact, his and name NE2, pose and name O3
color 0x444444, contact
set label_distance_digits, 2
set dash_length, 0.22

orient (his or (pose within 5 of (his and name NE2)))
zoom (his or (pose within 5.5 of (his and name NE2))), 2.2
turn y, -25
ray 1000, 720
png /tmp/pm/figB.png, dpi=300
