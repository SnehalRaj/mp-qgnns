"""Render the 11 Dec radar and real MP-QGNN experiments to plots and PDF."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "radar_2026_12_11"
OUT = ROOT / "output" / "pdf"
PLOTS = OUT / "plots_2026_12_11"


def load(name):
    return json.loads((RESULTS / f"{name}.json").read_text())


def savefig(name):
    PLOTS.mkdir(parents=True, exist_ok=True)
    path = PLOTS / name
    plt.tight_layout(); plt.savefig(path, dpi=190, bbox_inches="tight"); plt.close()
    return path


def plots(readout, boundary, shots):
    rm = readout["summary"]["all_10_seed_median_gap_percent"]
    order = ["amplitude", "z", "z_ring", "z_all"]
    labels = ["Raw amplitudes\n(not direct hardware readout)", "Z occupations", "Z + ring\ncoherences", "Z + all\ncoherences"]
    vals = [rm[x] for x in order]
    plt.figure(figsize=(7.2, 3.7)); bars = plt.bar(labels, vals, color=["#667085", "#D95F59", "#2A9D8F", "#E9A23B"])
    plt.ylabel("Extra tour length above optimum (%)\nlower is better")
    plt.title("A five-setting physical readout matched raw amplitudes")
    for b, v in zip(bars, vals): plt.text(b.get_x()+b.get_width()/2, v+.04, f"{v:.2f}%", ha="center", fontsize=8)
    plt.ylim(0, max(vals)*1.25)
    p1 = savefig("readout_gap.png")

    bm = boundary["summary"]["median_gap_percent"]
    order = ["coherent", "magnitude", "partial", "magnitude_detached"]
    labels = ["Coherent", "Measure /\nre-encode", "50:50\npartial", "Same forward,\ndetached gradient"]
    vals = [bm[x] for x in order]
    plt.figure(figsize=(7.2, 3.7)); bars = plt.bar(labels, vals, color=["#365E8D", "#2A9D8F", "#8A5FBF", "#D95F59"])
    plt.ylabel("Extra tour length above optimum (%)\nlower is better")
    plt.title("The boundary gain came from gradients, not lost coherence")
    for b, v in zip(bars, vals): plt.text(b.get_x()+b.get_width()/2, v+.06, f"{v:.2f}%", ha="center", fontsize=8)
    plt.ylim(0, max(vals)*1.25)
    p2 = savefig("boundary_gap.png")

    sm = shots["summary"]["all_10_seed_median_gap_percent"]
    order = ["exact", "uniform", "threshold", "rank"]
    labels = ["Exact\nprobabilities", "Uniform\nshots", "Threshold\nuncertainty", "Rank-margin\nallocation"]
    vals = [sm[x] for x in order]
    plt.figure(figsize=(7.2, 3.7)); bars = plt.bar(labels, vals, color=["#667085", "#365E8D", "#E9A23B", "#2A9D8F"])
    plt.ylabel("Extra tour length above optimum (%)\nlower is better")
    plt.title("Same 240-shot budget, different allocation target")
    for b, v in zip(bars, vals): plt.text(b.get_x()+b.get_width()/2, v+.06, f"{v:.2f}%", ha="center", fontsize=8)
    plt.ylim(0, max(vals)*1.25)
    p3 = savefig("shot_gap.png")
    return p1, p2, p3


def footer(canvas, doc):
    canvas.saveState(); canvas.setFont("Helvetica", 8); canvas.setFillColor(colors.HexColor("#667085"))
    canvas.drawString(18*mm, 10*mm, "Quantum ML radar - 11 December 2026")
    canvas.drawRightString(192*mm, 10*mm, f"Page {doc.page}"); canvas.restoreState()


def cells(rows, head_style, body_style):
    return [[Paragraph(str(v), head_style) for v in rows[0]]] + [[Paragraph(str(v), body_style) for v in r] for r in rows[1:]]


def table(rows, widths, styles, header="#17324D"):
    t = Table(cells(rows, styles["TH"], styles["TD"]), colWidths=widths, repeatRows=1)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (-1,0), colors.HexColor(header)), ("TEXTCOLOR", (0,0), (-1,0), colors.white),
        ("VALIGN", (0,0), (-1,-1), "TOP"), ("GRID", (0,0), (-1,-1), .3, colors.HexColor("#CBD5E1")),
        ("ROWBACKGROUNDS", (0,1), (-1,-1), [colors.white, colors.HexColor("#F4F7FA")]),
    ]))
    return t


def score_for(name, decision):
    if name == "Physical readout": return (8.0, 8.0, 8.5, 9.0)
    if name == "Coherent boundary": return (3.0, 6.0, 5.0, 7.5)
    if decision == "PASS": return (7.5, 6.5, 8.0, 8.5)
    if decision == "PIVOT": return (5.5, 6.5, 7.0, 8.0)
    return (3.5, 5.5, 6.0, 7.0)


def build_pdf(readout, boundary, shots, images):
    OUT.mkdir(parents=True, exist_ok=True)
    pdf = OUT / "mp_qgnn_radar_2026_12_11.pdf"
    ss = getSampleStyleSheet()
    styles = {
        "TITLE": ParagraphStyle("TitleX", parent=ss["Title"], fontName="Helvetica-Bold", fontSize=22, leading=26, textColor=colors.HexColor("#17324D"), alignment=TA_CENTER),
        "H2": ParagraphStyle("H2X", parent=ss["Heading2"], fontName="Helvetica-Bold", fontSize=15, leading=18, textColor=colors.HexColor("#17324D"), spaceBefore=7, spaceAfter=5),
        "BODY": ParagraphStyle("BodyX", parent=ss["BodyText"], fontSize=9.5, leading=13, spaceAfter=6),
        "SMALL": ParagraphStyle("SmallX", parent=ss["BodyText"], fontSize=8, leading=10),
        "TD": ParagraphStyle("TDX", parent=ss["BodyText"], fontSize=7, leading=8.5, spaceAfter=0),
        "TH": ParagraphStyle("THX", parent=ss["BodyText"], fontName="Helvetica-Bold", textColor=colors.white, fontSize=7, leading=8.5, spaceAfter=0),
    }
    doc = SimpleDocTemplate(str(pdf), pagesize=A4, leftMargin=18*mm, rightMargin=18*mm, topMargin=16*mm, bottomMargin=17*mm)
    story = [Paragraph("Quantum ML radar: papers to MP-QGNN evidence", styles["TITLE"]), Spacer(1, 3*mm),
             Paragraph("Plain-English research note from real repository runs", ss["Heading3"]),
             Paragraph("A tour gap of 2% means the decoded route is 2% longer than the exact shortest route. Lower is better. Every experiment below uses the real SnehalRaj/mp-qgnns TSP model and exact tours generated by its data path.", styles["BODY"])]
    lit = [
        ["Rank", "Paper (date)", "What is new", "Evidence / judgment"],
        ["1", "Learning What to Measure (6 Dec)", "Search the measured Pauli observables jointly with their grouped-shot cost.", "DATE 2027; simulator and finite-shot tests; one controller seed; no code. READ."],
        ["2", "Coherent inter-layer data in QNNs (7 Dec)", "Keep amplitude-level features coherent between block-diagonal layers.", "First-version theorem; no code or device test; postselection cost matters. READ."],
        ["3", "Optimizing Quantum Measurement Shots (5 Dec)", "Predict a circuit's shot-fidelity curve from similar records and invert it for a budget.", "327 circuits and one IBM validation; no public code. READ."],
        ["4", "Quantum Spectral Adapter (7 Dec)", "Use paired circuits to update blocks of leading singular directions.", "Simulator only; classical MBSA has best perplexity; no code. TRACK."],
        ["5", "Large-scale QNNs ready for hardware, v2 (7 Dec)", "Train order-parameter classifiers with finitely measured noisy loss; simulations to 550 qubits.", "Revised theory/simulation; no QPU run or public code. SKIM."],
    ]
    story += [table(lit, [11*mm, 49*mm, 73*mm, 39*mm], styles), Spacer(1, 4*mm), Paragraph("Experiment scorecard", styles["H2"])]
    score_rows = [["Project", "Paper chance", "Novelty", "Impact", "Community fit", "Decision"]]
    for name, result in [("Physical readout", readout), ("Coherent boundary", boundary), ("Adaptive shots", shots)]:
        vals = score_for(name, result["summary"]["decision"])
        score_rows.append([name, *[f"{v:.1f}/10" for v in vals], result["summary"]["decision"]])
    story += [table(score_rows, [49*mm, 24*mm, 21*mm, 20*mm, 26*mm, 23*mm], styles, "#365E8D"),
              Paragraph("Scores are research judgment after the runs. Impact means how many adjacent QML papers or evaluation practices the idea could affect; it is not a citation forecast.", styles["SMALL"]), PageBreak()]

    r = readout["summary"]; rm = r["all_10_seed_median_gap_percent"]
    story += [Paragraph("1. Physical observable readout - PASS", styles["H2"]),
              Paragraph("Idea: the original edge head reads all 20 amplitudes of a six-qubit, weight-three state. Hardware does not hand us amplitudes. We replaced them with measurable qubit occupations and number-conserving hopping coherences.", styles["BODY"]),
              Paragraph("Success rule: stay within 3.0 tour-gap points of the amplitude head on at least 3/5 paired seeds, using at most six grouped settings. Stop if the full one-body readout is more than 8.0 points worse.", styles["BODY"]),
              Image(str(images[0]), width=166*mm, height=85*mm),
              Paragraph(f"Result: Z-only missed some signal ({rm['z']:.2f}%). Adding only ring coherences gave {rm['z_ring']:.2f}% versus {rm['amplitude']:.2f}% for raw amplitudes, using five settings. All five primary seeds were within the limit, and the five untouched confirmation seeds favored the ring readout by {abs(r['confirmation_ring_minus_amplitude_points']):.2f} points. The larger all-coherence set was worse ({rm['z_all']:.2f}%), so more observables were not automatically better.", styles["BODY"]),
              Paragraph("Limit: this is exact-state simulation with grouping counts, not compiled hardware shots or readout noise. Next: finite-shot training and a device-derived error model on QM9/TSP.", styles["BODY"]), PageBreak()]

    b = boundary["summary"]; bm = b["median_gap_percent"]
    story += [Paragraph("2. Coherent inter-layer data - STOP", styles["H2"]),
              Paragraph("Idea: compare the existing coherent two-layer state with ideal computational-basis measurement followed by square-root re-encoding. This keeps probabilities but loses amplitude signs.", styles["BODY"]),
              Paragraph("Success rule: coherence must improve median gap by at least 2.0 points, win 4/5 paired seeds, and the 50:50 boundary must lie between the endpoints.", styles["BODY"]),
              Image(str(images[1]), width=166*mm, height=85*mm),
              Paragraph(f"Result: coherence did not win: {bm['coherent']:.2f}% versus {bm['magnitude']:.2f}% for measure/re-encode, only 2/5 paired wins. The partial boundary was worse ({bm['partial']:.2f}%). The causal control used the same magnitude forward values but detached the boundary gradient; it fell to {bm['magnitude_detached']:.2f}%. Therefore the apparent magnitude gain is mainly an optimization effect, not evidence that losing coherence helps representation.", styles["BODY"]),
              Paragraph("Limit: the measurement boundary assumes noiseless, infinite-shot probabilities and free state preparation. Do not build a paper around this version.", styles["BODY"]), PageBreak()]

    s = shots["summary"]; sm = s["all_10_seed_median_gap_percent"]
    story += [Paragraph(f"3. Decoder-aware shot allocation - {s['decision']}", styles["H2"]),
              Paragraph("Idea: after training, estimate every undirected edge probability with the same total budget of 240 Bernoulli shots. Uniform allocation is the baseline. The first policy targets probabilities near 0.5; the revision targets small ranking margins because greedy TSP decoding chooses the next edge by rank, not by a 0.5 threshold.", styles["BODY"]),
              Paragraph("Success rule: rank allocation must recover at least half of uniform sampling's extra gap over exact probabilities, win 4/5 primary seeds, and stay within 1.0 point of exact decoding.", styles["BODY"]),
              Image(str(images[2]), width=166*mm, height=85*mm),
              Paragraph(f"Result: exact {sm['exact']:.2f}%, uniform {sm['uniform']:.2f}%, threshold {sm['threshold']:.2f}%, rank-margin {sm['rank']:.2f}%. The pre-registered decision is {s['decision']}; rank recovered {s['excess_gap_recovered_percent']:.1f}% of uniform's excess gap and won {s['rank_paired_wins']}/5 primary seeds.", styles["BODY"]),
              Paragraph("Limit: allocation sees exact model probabilities, so this measures achievable value before online-estimation overhead. Noise is independent Bernoulli sampling, not a correlated device channel.", styles["BODY"]), PageBreak()]

    story += [Paragraph("Community fit and collaboration targets", styles["H2"]),
              Paragraph("The strongest current QML direction is not another generic variational classifier. It is a structured model with a proof or mechanism, a realistic measurement interface, and an honest dequantization or train-classical/deploy-quantum control. The physical-readout PASS fits that direction: it changes MP-QGNN from amplitude access to a small observable family and creates a falsifiable shot-cost story.", styles["BODY"]),
              Paragraph("Potential collaborator 1: Nouhaila Innan / Muhammad Shafique (NYU Abu Dhabi). Concrete question: can their cost-aware observable search be restricted to number-conserving one-body MP-QGNN observables and evaluated with compiled QWC cost rather than the present analytic five-setting count?", styles["BODY"]),
              Paragraph("Potential collaborator 2: Tong Li / Lei Yang (George Mason). Concrete question: can their offline shot-fidelity curve predictor optimize downstream tour regret, and what probe data would be needed to transfer a budget from TSP-6 to TSP-7?", styles["BODY"]),
              Paragraph("Potential collaborator 3: Yu Huang / Ming Yang (Anhui University). Concrete question: which boundary information measure best matches the sign-loss ablation, and how should the gradient-confounding control be incorporated into a coherent-versus-measured theorem? No email was sent.", styles["BODY"]),
              Paragraph("Most actionable direction: turn the physical-readout PASS into a two-axis study of graph-size transfer and finite-shot/device cost, with the amplitude head retained only as an upper bound and Z-only/all-coherence readouts as controls.", styles["BODY"])]
    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    return pdf


def main():
    r, b, s = load("readout"), load("boundary"), load("shots")
    print(build_pdf(r, b, s, plots(r, b, s)))


if __name__ == "__main__": main()
