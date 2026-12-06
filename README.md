# RangSetu

**Making textbook figures readable for colour-blind students.**

About 1 in 36 Indian schoolboys has red-green colour vision deficiency (CVD), and most never find out. Textbook maps, charts and diagrams often use colour as the only clue. RangSetu checks a figure, scores how readable it stays for colour-blind readers, and recolours it if it fails, changing as little as possible so it still looks good to everyone.

Built for Mumbai University's Aavishkar research convention by Niran Koundar (BSc Data Science, SIES College, Sion).

## What it does

1. **Finds the key colours** in a figure (k-means clustering in CIELAB colour space; whites, blacks and greys are ignored).
2. **Simulates colour-blind vision** for red-blind (protan) and green-blind (deutan) readers using the Machado et al. (2009) model.
3. **Scores the figure (0–100)**: colour pairs that look clearly different normally but collapse below a CIEDE2000 gap of τ in a colour-blind view are counted as lost, weighted by area. Any collapsing pair fails the figure.
4. **Fixes it**:
   - **Gentle (default):** changes only the clashing colours, turning their hue towards blue or yellow (which colour-blind readers still see) and keeping them bright. Shading and texture are kept.
   - **Strong:** replaces every colour with the colour-blind-safe Okabe–Ito palette.
5. **Re-scores** the fixed figure so you can see the improvement.

## Run it

You need Python 3.10 or newer.

```bash
pip install -r requirements.txt
streamlit run app.py
```

On Windows you can also double-click `run_windows.bat`; on Mac/Linux run `./run_mac_linux.sh`.
The app opens at http://localhost:8501. Upload a PNG or JPG figure, or try the ones in `samples/`.

## Files

| File | What it is |
| --- | --- |
| `app.py` | Streamlit web app: upload, score, simulate, fix, download |
| `rangsetu_score.py` | Key colours, CVD simulation, scoring |
| `rangsetu_fix.py` | Gentle and strong recolouring |
| `samples/` | Five test figures with made-up data (map, pie, bar chart, line graph, cell diagram) |

## Sample results

| Figure | Score before | Score after gentle fix |
| --- | --- | --- |
| Rainfall map | 40.1 | 100 |
| Land-use pie chart | 45.8 | 100 |
| Crop bar chart | 0.0 | 100 |
| Heating line graph | 55.5 | 100 |
| Plant cell diagram | 98.2 (fails: small red/green parts clash) | 100 |

## Roadmap

- Audit the full NCERT Class 7–10 textbooks and report failure rates by subject and chapter
- Calibrate the threshold τ against human labels
- Task-based study with colour-blind volunteers (printed vs fixed figures)
- Batch mode for whole PDFs

## Prior work

Prajapati & Goyal (2025), *Enhancing Ishihara and educational images using machine learning*, Frontiers in AI, recoloured educational images with daltonization. RangSetu differs by auditing whole textbooks, changing only clashing colours, and testing with a question-answering task.

## Licence

MIT
