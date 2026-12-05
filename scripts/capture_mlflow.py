"""Capture the real local MLflow UI after starting the server (see README)."""
import sys
import re
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from playwright.sync_api import sync_playwright
from sentiment import ROOT, configure_mlflow

mlflow = configure_mlflow()
experiment = mlflow.get_experiment_by_name("Airline Emoji Sentiment")
with sync_playwright() as p:
    browser = p.chromium.launch(executable_path="/usr/bin/google-chrome", headless=True,
                               args=["--no-sandbox", "--disable-dev-shm-usage"])
    page = browser.new_page(viewport={"width": 1920, "height": 1080}, device_scale_factor=1)
    page.goto(f"http://127.0.0.1:5000/#/experiments/{experiment.experiment_id}", wait_until="domcontentloaded", timeout=60000)
    page.get_by_text("Airline Emoji Sentiment", exact=True).first.wait_for(timeout=60000)
    # Wait for actual run data; no fabricated UI or overlaid results.
    page.wait_for_function("document.body.innerText.includes('BERT_Variant') || document.body.innerText.includes('LR_TFIDF')", timeout=60000)
    confirm = page.get_by_role("button", name="Confirm", exact=True)
    if confirm.is_visible():
        confirm.click()
    search = page.locator('input[type="search"]')
    search.fill("tags.family = 'traditional ML'")
    search.press("Enter")
    page.wait_for_function("document.body.innerText.includes('26 matching runs')", timeout=60000)
    page.get_by_role("button", name="Columns", exact=True).click()
    for attribute in ["Dataset", "Source"]:
        page.locator(".du-bois-light-tree-title").filter(has_text=re.compile(f"^{attribute}$")).click()
    for column in ["accuracy", "f1_macro", "precision_macro", "recall_macro", "variant", "feature"]:
        page.get_by_placeholder("Search columns").fill(column)
        page.locator(".du-bois-light-tree-title").filter(has_text=re.compile(f"^{column}$")).click()
    page.get_by_role("button", name="Columns", exact=True).click()
    page.get_by_placeholder("Search columns").wait_for(state="hidden")
    page.wait_for_function("document.body.innerText.includes('f1_macro')", timeout=15000)
    page.screenshot(path=str(ROOT / "screenshots/mlflow_experiments.png"), full_page=False)
    print("Saved", ROOT / "screenshots/mlflow_experiments.png")
    browser.close()
