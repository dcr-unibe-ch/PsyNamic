"""Test performance of the selected classification models and the NER model by source database (all / pubmed / other)."""
import os
import shutil
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))  # PsyNamic
BERT_VS_LLMS = os.path.join(os.path.dirname(ROOT), "PsyNamic-BERTvsLLMs")
SOURCE_CSV = os.path.join(HERE, "asreview_source_database.csv")  # record_id + "Database" of the ASReview xlsx
NER_PRED = os.path.join(ROOT, "model/test_predictions/biomedbert-abstract_ner_bio_20261106_test_predictions_formatted.csv")


def load_source_database() -> pd.Series:
    source = pd.read_csv(SOURCE_CSV)
    source["record_id"] = source["record_id"].astype(int)
    return source.set_index("record_id")["Database"]


def eval_classification(db_of: pd.Series) -> pd.DataFrame:
    """Runs evaluate_selected_models on copies of the test predictions filtered by source."""
    sys.path.insert(0, os.path.join(ROOT, "model"))
    import analyse_performance as ap

    selected = pd.read_csv(os.path.join(ROOT, "model/evaluation/selected_models.csv"))
    best_models = dict(zip(selected["task"], selected["model"]))
    thresholds_file = os.path.join(ROOT, "model/performance_plots/thresholds.csv")
    exp_src = os.path.join(ROOT, "model/experiments")

    subsets = {"all": lambda d: d.notna() | d.isna(), "pubmed": lambda d: d == "pubmed", "other": lambda d: d != "pubmed"}
    results, counts = [], []
    for name, keep in subsets.items():
        mirror = os.path.join(HERE, "runs", name, "experiments")
        os.makedirs(mirror, exist_ok=True)
        for task, model in best_models.items():
            ap.EXPERIMENTS_PATH = exp_src
            run = ap.find_model_path(task, model)
            dst = os.path.join(mirror, run)
            os.makedirs(dst, exist_ok=True)
            shutil.copy(os.path.join(exp_src, run, "params.json"), dst)
            pred = pd.read_csv(os.path.join(exp_src, run, "test_predictions.csv"), encoding="utf-8")
            d = pred["id"].map(db_of)
            if d.isna().any():
                raise ValueError(f"{task}: {d.isna().sum()} test ids without source database")
            pred[keep(d)].to_csv(os.path.join(dst, "test_predictions.csv"), index=False, encoding="utf-8")
            counts.append({"Subset": name, "Task": task, "n": int(keep(d).sum()), "n_all": len(pred)})
        ap.EXPERIMENTS_PATH = mirror
        df = ap.evaluate_selected_models(best_models, thresholds_file, os.path.join(HERE, "runs", name))
        df.insert(0, "Subset", name)
        results.append(df)

    res = pd.concat(results, ignore_index=True).merge(pd.DataFrame(counts), on=["Subset", "Task"])

    # Check: "all" reproduces the reported evaluation
    ref = pd.read_csv(os.path.join(ROOT, "model/evaluation/test_performance_selected.csv")).set_index("Task")
    mine = res[res["Subset"] == "all"].set_index("Task")
    diff = (mine["Weighted F1"] - ref.loc[mine.index, "Weighted F1"]).abs().max()
    print(f"\nMax |F1 difference| 'all' vs test_performance_selected.csv: {diff:.2e}")
    return res


def eval_ner(db_of: pd.Series) -> pd.DataFrame:
    """Runs collect_ner_metrics (PsyNamic-BERTvsLLMs) on copies of the NER test predictions filtered by source."""
    os.environ.setdefault("OPENAI_API_KEY", "unused")  # evaluate_zero_shot needs it at import
    import huggingface_hub
    huggingface_hub.login = lambda *a, **k: None  # icl_predict calls login() at import
    sys.path[:0] = [BERT_VS_LLMS, os.path.join(BERT_VS_LLMS, "evaluation"), os.path.join(BERT_VS_LLMS, "bert_baseline")]
    os.chdir(BERT_VS_LLMS)
    from analyse_baseline import collect_ner_metrics

    pred = pd.read_csv(NER_PRED)
    d = pred["id"].map(db_of)
    print(f"NER test records: {len(pred)}, without source: {d.isna().sum()}, by source: {d.value_counts().to_dict()}")

    out = []
    for name, keep in {"all": d.notna() | d.isna(), "pubmed": d == "pubmed", "other": d.notna() & (d != "pubmed")}.items():
        pdir = os.path.join(HERE, "runs", "ner", name, "predictions")
        os.makedirs(pdir, exist_ok=True)
        pred[keep].to_csv(os.path.join(pdir, os.path.basename(NER_PRED)), index=False)
        collect_ner_metrics(pdir)
        r = pd.read_csv(os.path.join(os.path.dirname(pdir), "ner_performance.csv"))
        r.insert(0, "Subset", name)
        r["n"] = int(keep.sum())
        out.append(r)
    res = pd.concat(out, ignore_index=True)

    # Check: "all" reproduces the reported evaluation
    ref = pd.read_csv(os.path.join(BERT_VS_LLMS, "bert_baseline/ner_performance.csv"))
    ref = ref[ref["Model"] == "biomedbert-abstract"].set_index("Metric")["Score"]
    mine = res[res["Subset"] == "all"].set_index("Metric")["Score"]
    print(f"Max |difference| 'all' vs ner_performance.csv: {(mine - ref.loc[mine.index]).abs().max():.2e}")
    print(res[res["Metric"].isin(["f1_dosage", "precision_dosage", "recall_dosage"])].to_string())
    return res


def main():
    db_of = load_source_database()
    eval_classification(db_of).to_csv(os.path.join(HERE, "test_performance_by_source.csv"), index=False)
    eval_ner(db_of).to_csv(os.path.join(HERE, "ner_performance_by_source.csv"), index=False)


if __name__ == "__main__":
    main()
