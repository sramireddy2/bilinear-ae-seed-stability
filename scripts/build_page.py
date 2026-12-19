"""Build a single web page from WRITEUP.md (figures copied next to it).

    python scripts/build_page.py            # writes page/index.html and page/figures/*.png
"""
import pathlib
import re
import shutil

import markdown

ROOT = pathlib.Path(__file__).resolve().parents[1]
CSS = """
:root {
  /* one reading column, tables and figures allowed to be a little wider; light only, because the figures are */
  --paper: #fbfbf9; --ink: #1c2126; --muted: #5b6570; --rule: #dcdfe3; --accent: #1f6fd0; --band: #f1f3f5;
  --display: "Source Serif 4", Georgia, "Times New Roman", serif;
  --body: "IBM Plex Sans", "Segoe UI", Helvetica, Arial, sans-serif;
  color-scheme: light;
}
* { box-sizing: border-box; }
html { background: var(--paper); }
body { margin: 0; background: var(--paper); color: var(--ink); font: 17px/1.6 var(--body); }
main { max-width: 46rem; margin: 0 auto; padding: 3rem 1.25rem 5rem; }
h1, h2, h3 { font-family: var(--display); line-height: 1.2; text-wrap: balance; }
h1 { font-size: 2.1rem; margin: 0 0 0.75rem; font-weight: 600; }
h2 { font-size: 1.45rem; margin: 2.75rem 0 0.6rem; padding-top: 1.1rem; border-top: 1px solid var(--rule); font-weight: 600; }
h3 { font-size: 1.15rem; margin: 1.75rem 0 0.4rem; }
p, ul, ol { margin: 0 0 1rem; }
li { margin-bottom: 0.35rem; }
a { color: var(--accent); }
a:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
em { color: var(--muted); }
p > em:only-child { display: block; font-size: 0.9rem; font-style: normal; }
code { font: 0.88em ui-monospace, "Cascadia Mono", Consolas, monospace; background: var(--band); padding: 0.08em 0.3em; border-radius: 3px; }
img { display: block; max-width: 100%; height: auto; margin: 1.25rem auto 0.5rem; border: 1px solid var(--rule); border-radius: 4px; background: #fff; }
.table { overflow-x: auto; margin: 0 0 1.25rem; }
table { border-collapse: collapse; width: 100%; font-size: 0.92rem; font-variant-numeric: tabular-nums; }
th, td { text-align: left; padding: 0.45rem 0.7rem 0.45rem 0; border-bottom: 1px solid var(--rule); vertical-align: top; }
th { font-weight: 600; border-bottom: 2px solid var(--ink); }
#takeaway + p { background: var(--band); border-left: 3px solid var(--accent); padding: 1rem 1.15rem; border-radius: 0 4px 4px 0; }
"""


def main():
    text = (ROOT / "WRITEUP.md").read_text(encoding="utf-8")
    title = re.match(r"# (.+)", text).group(1).strip()
    body = markdown.markdown(text, extensions=["tables", "toc"])
    body = body.replace("<table>", '<div class="table"><table>').replace("</table>", "</table></div>")
    # links to other files of the repository do not exist on the page
    body = re.sub(r'<a href="(?!https?://|#)[^"]*">([^<]*)</a>', r"\1", body)
    search = ("A short research write-up on whether the latents of bilinear autoencoders reappear when the model is "
              "retrained with a different random seed, compared with TopK sparse autoencoders, and how the two compare at "
              "matched sparsity. Text with tables and five figures, read top to bottom. Interpretability research note.")
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Bilinear autoencoder seed stability</title>
<meta name="claude:search" content="{search}">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;600&family=Source+Serif+4:wght@600&display=swap">
<style>{CSS}</style>
</head>
<body>
<main>
{body}
</main>
</body>
</html>
"""
    out = ROOT / "page"
    (out / "figures").mkdir(parents=True, exist_ok=True)
    for name in set(re.findall(r'src="figures/([^"]+)"', html)):
        shutil.copy(ROOT / "figures" / name, out / "figures" / name)
    (out / "index.html").write_bytes(html.encode("utf-8"))
    print(f"{title}\nwrote {out / 'index.html'} with {len(list((out / 'figures').iterdir()))} figures")


if __name__ == "__main__":
    main()
