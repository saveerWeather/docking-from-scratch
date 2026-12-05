# 1G9V: hbond's failure mode.  The point is a COUNT.
#
# Run from the repository root, after generating the two pose PDBs:
#   python src/make_hbond_failure_poses.py --out results/poses_fig
#   pymol -cq src/pymol/fig_hbond_failure.pml
#
# (a) the crystal pose makes ONE contact inside the window the term rewards,
#     worth 0.3125.
# (b) decoy 36, 9.87 A away by RMSD, makes FIVE, worth 1.8446.
#
# hbond is the only decisive term for this comparison, so that difference is
# the whole reason the decoy outscores the crystal pose.
#
# No cartoon: the protein body is not the subject and mixing it with stick
# sidechains reads as two drawings at once.  Only the ligand and the four
# residues that donate or accept are shown, so the dashes are the only thing
# to count.

reinitialize
bg_color white
set ray_opaque_background, 1
set orthoscopic, 1
set antialias, 2
set dash_gap, 0.30
set dash_width, 4.0
set dash_round_ends, 0
set label_size, 12
set label_font_id, 7
set label_outline_color, white
set stick_radius, 0.20
set valence, 0

load data/RECEPTOR/1G9V_receptor.pdb, rec
load results/poses_fig/1G9V_cryst.pdb, cryst
load results/poses_fig/1G9V_decoy36.pdb, decoy

hide everything
remove rec and solvent
remove rec and hydro

select parts, rec and sidechain and ( \
    (chain A and resi 99  and resn LYS) or \
    (chain C and resi 541 and resn ARG) or \
    (chain B and resi 308 and resn ASN) or \
    (chain B and resi 235 and resn TYR) )
# whole pocket as sticks
select shell, byres (rec and polymer within 3.7 of (cryst or decoy))
show sticks, shell
set stick_radius, 0.20, shell

color 0xe79cb1, shell and elem C
color 0xe79cb1, shell and elem N
color 0xe79cb1, shell and elem O

set depth_cue, 0
set fog_start, 1.0
set ray_trace_fog, 0

show sticks, parts
set stick_radius, 0.13, parts
color 0xd4788f, parts and elem C
color 0x3b7dd8, parts and elem N
color 0xd44a4a, parts and elem O


show sticks, cryst
show sticks, decoy
color 0x1f5fa0, cryst and elem C
color 0xe6550d, decoy and elem C
color 0xd44a4a, (cryst or decoy) and elem O
color 0x3b7dd8, (cryst or decoy) and elem N


orient cryst or decoy or parts
zoom cryst or decoy or parts, 3.0
turn x, -6
turn x, 18
clip slab, 200

python
import os
OUT = os.environ["SP"]

def shot(path):
    cmd.ray(1500, 1250)
    cmd.png(path, dpi=300)

cmd.disable("decoy")
cmd.distance("hb_a", "cryst and name O16",
             "rec and chain A and resi 99 and name NZ")
cmd.color("0x1f5fa0", "hb_a")
cmd.hide("labels", "hb_a")
shot(os.path.join(OUT, "panelA.png"))

cmd.delete("hb_a")
cmd.disable("cryst")
cmd.enable("decoy")
for n, (la, ch, ri, ra) in enumerate([
        ("O16", "C", 541, "NE"), ("O16", "C", 541, "NH2"),
        ("O2", "B", 308, "ND2"), ("O2", "B", 235, "OH"),
        ("O7", "B", 235, "OH")]):
    nm = "hb_b%d" % n
    cmd.distance(nm, "decoy and name %s" % la,
                 "rec and chain %s and resi %d and name %s" % (ch, ri, ra))
    cmd.color("0xe6550d", nm)
    cmd.hide("labels", nm)
shot(os.path.join(OUT, "panelB.png"))
print("panels -> " + OUT)
python end
