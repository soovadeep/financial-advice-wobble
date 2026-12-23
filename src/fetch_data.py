"""Download every public data file the scripts in this repo read, into data/ (not committed).

  SCF 2007-09 panel, full public file (scf2009ps.zip -> p09pi6.dta): both waves' risk answers.
  SCF 2007-09 panel, summary extract (rscfp2009panelexcel.zip): the columns the scripts use are saved as
    data/scfp2009panel_small.csv, so the 47 MB workbook is read only once.
  SCF 2022 (scfp2022excel.zip, scf2022s.zip): the households of the response curves (llm_robust.py curve).
  Basel-Berlin Risk Study (Frey et al. 2017, OSF osf.io/rce7g, CC-BY 4.0): questionnaire scores and raw
    answers of the main session and of the Berlin and Basel retests.
  Retest correlations of risk questions in other panels (Bagaini et al. 2025, github.com/cdsbasel/temprisk): the files of
    the panels that ask the same four-statement question (HILDA, PHF, SHARE), for same_question_panels.py.

All Federal Reserve files are public domain. Files already present are skipped. The Federal Reserve
site refuses Python's default user agent, so downloads here send a plain browser one.

Run: python3 src/fetch_data.py   (about 180 MB of downloads, a few minutes)
"""
import os
import urllib.request
import zipfile

import pandas as pd

import scf_panel_retest

DATA = scf_panel_retest.DATA
FED = "https://www.federalreserve.gov/econres/files/"
PANEL_XLSX = FED + "rscfp2009panelexcel.zip"
PANEL_COLS = ["YY1", "Y1", "WGT09", "AGE07", "EDCL07", "INCOME07", "NETWORTH07", "FIN07", "EQUITY07", "RISK07", "RISK09",
              "AGE09", "EDCL09", "INCOME09", "NETWORTH09", "FIN09", "EQUITY09", "MARRIED07", "MARRIED09", "KIDS07", "KIDS09",
              "OCCAT107", "OCCAT109", "HHOUSES07", "HHOUSES09", "HBUS07", "HBUS09", "LATE6007", "LATE6009", "USPELL07",
              "USPELL09", "LIQ07", "RETQLIQ07", "DEBT07", "HOUSECL07", "MRTHEL07"]
OSF = {
    "": {"quest_scores.csv": "tckbj", "quest_raw.csv": "hb2mu"},
    "retest_berlin": {"quest_scores.csv": "a72nk", "quest_raw.csv": "786rx"},
    "retest_basel": {"quest_scores.csv": "5bdae", "quest_raw.csv": "mkadx"},
}

TEMPRISK = "https://raw.githubusercontent.com/cdsbasel/temprisk/f8060f11a45f286e4d142879cd9be306d8b27c76/processing/output/temp_stability/"
PANELS = ["HILDA", "PHF"] + ["SHARE_" + c for c in ("Austria", "Belgium", "Czech_Rep", "Denmark", "Estonia", "France", "Germany", "Israel", "Italy",
                                                    "Netherlands", "Slovenia", "Spain", "Sweden", "Switzerland")]


def panel_small():
    out = os.path.join(DATA, "scfp2009panel_small.csv")
    if os.path.exists(out) and list(pd.read_csv(out, nrows=0)) == PANEL_COLS:
        return
    path = os.path.join(DATA, "rscfp2009panelexcel.zip")
    if not os.path.exists(path):
        urllib.request.urlretrieve(PANEL_XLSX, path)
    with zipfile.ZipFile(path) as z, z.open("SCFP2009panel.xlsx") as f:
        pd.read_excel(f, usecols=PANEL_COLS)[PANEL_COLS].to_csv(out, index=False)


def scf2022():
    for z in ("scfp2022excel.zip", "scf2022s.zip"):
        path = os.path.join(DATA, z)
        if not os.path.exists(path):
            urllib.request.urlretrieve(FED + z, path)
            with zipfile.ZipFile(path) as f:
                f.extractall(DATA)


def basel_berlin():
    for folder, files in OSF.items():
        os.makedirs(os.path.join(DATA, folder), exist_ok=True)
        for name, key in files.items():
            path = os.path.join(DATA, folder, name)
            if not os.path.exists(path):
                urllib.request.urlretrieve(f"https://osf.io/download/{key}/", path)


def other_panels():
    os.makedirs(os.path.join(DATA, "temprisk"), exist_ok=True)
    for name in PANELS:
        path = os.path.join(DATA, "temprisk", f"{name}_retest_data.csv")
        if not os.path.exists(path):
            urllib.request.urlretrieve(TEMPRISK + os.path.basename(path), path)


if __name__ == "__main__":
    opener = urllib.request.build_opener()
    opener.addheaders = [("User-Agent", "Mozilla/5.0")]
    urllib.request.install_opener(opener)
    os.makedirs(DATA, exist_ok=True)
    scf_panel_retest.fetch()
    panel_small()
    scf2022()
    basel_berlin()
    other_panels()
    print("data ready in", DATA)
