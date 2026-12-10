"""Streamlit interface: python -m streamlit run Code/app.py."""

import json
from datetime import date, time

import pandas as pd
from catboost import CatBoostClassifier

from Code.Reading_file import load_data, train_test
from Code.train_tree import LABELS, MODEL_DIR, prepare_features


def load_assets():
    model = CatBoostClassifier()
    model.load_model(str(MODEL_DIR / "delay.cbm"))
    report = json.loads((MODEL_DIR / "metrics.json").read_text(encoding="utf-8"))
    df = load_data()
    train, _ = train_test(df)
    # Only offer route/airline combinations seen during training.
    routes = (
        df.loc[train]
        .groupby(["origin", "dest", "airline"], as_index=False)
        .agg(distance=("distance", "median"), flights=("distance", "size"))
    )
    return model, report, routes


def predict_flight(model, routes, origin, dest, airline, flight_date, dep_time):
    match = routes[(routes.origin == origin) & (routes.dest == dest) & (routes.airline == airline)]
    if match.empty:
        raise ValueError("Diese Kombination ist in den Trainingsdaten nicht vorhanden.")
    distance = float(match.iloc[0].distance)
    flight = pd.DataFrame(
        [
            {
                "month": flight_date.month,
                "day": flight_date.day,
                "airline": airline,
                "origin": origin,
                "dest": dest,
                "dep time": dep_time.hour * 100 + dep_time.minute,
                "distance": distance,
            }
        ]
    )
    # Use the same feature preparation as during training.
    values = model.predict_proba(prepare_features(flight))[0]
    probabilities = pd.Series(values, index=model.classes_).reindex(LABELS)
    return probabilities, distance, int(match.iloc[0].flights)


def show_prediction(st, model, report, routes):
    left, right = st.columns(2)
    origin = left.selectbox("Startflughafen", sorted(routes.origin.unique()))
    from_origin = routes[routes.origin == origin]
    dest = right.selectbox("Zielflughafen", sorted(from_origin.dest.unique()))
    airlines = from_origin.loc[from_origin.dest == dest, "airline"].unique()
    airline = st.selectbox("Fluggesellschaft", sorted(airlines))
    left, right = st.columns(2)
    flight_date = left.date_input("Datum", value=date(2025, 12, 10))
    dep_time = right.time_input("Geplante Abflugzeit (lokal)", value=time(16, 0), step=900)
    st.caption("Die Distanz wird automatisch aus den historischen Streckendaten übernommen.")

    if st.button("Prognose berechnen", type="primary"):
        p, distance, n = predict_flight(model, routes, origin, dest, airline, flight_date, dep_time)
        risk = p.iloc[3:].sum()
        st.subheader("Verspätungsprognose")
        left, right = st.columns(2)
        left.metric("Ab 15 Minuten", f"{risk:.1%}")
        right.metric("Ab 60 Minuten", f"{p.iloc[-1]:.1%}")
        threshold = report["binary"]["threshold"]
        warning = "Warnschwelle erreicht" if risk >= threshold else "Unterhalb der Warnschwelle"
        st.write(f"{warning} ({threshold:.0%}).")
        distribution = pd.DataFrame(
            {"Verspätung": LABELS, "Wahrscheinlichkeit (%)": p.to_numpy() * 100}
        )
        st.dataframe(
            distribution,
            hide_index=True,
            column_config={
                "Wahrscheinlichkeit (%)": st.column_config.ProgressColumn(
                    "Wahrscheinlichkeit (%)", min_value=0, max_value=100, format="%.1f %%"
                )
            },
        )
        st.caption(
            f"{origin} → {dest} · {airline} · {distance:,.0f} Meilen · "
            f"{n:,} Flüge dieser Kombination im Training."
        )
        st.caption(
            "Unter 5 min umfasst auch zu frühe Ankünfte. Warnung bedeutet keine sichere Verspätung."
        )


def show_evaluation(st, report):
    st.subheader("Modellbewertung")
    st.write(f"{report['total_count']:,} Flüge (2025), davon {report['test_count']:,} im Test.")
    st.caption("Training: Jan–Sep · Validierung: Okt · Test: Nov–Dez")
    keys = ["accuracy", "balanced_accuracy", "macro_f1"]
    comparison = pd.DataFrame(
        {
            "Baseline": [report["baseline"][k] for k in keys],
            "CatBoost": [report["model"][k] for k in keys],
        },
        index=["Accuracy", "Balanced Accuracy", "Macro-F1"],
    )
    st.table(comparison.map(lambda v: f"{v:.1%}"))
    st.caption("Die Baseline wählt immer die häufigste Trainingsklasse.")
    if report["pred_counts"][0] == report["test_count"]:
        st.caption("CatBoost sagt im aktuellen Test immer die Klasse unter 5 min voraus.")
    st.subheader("Warnung ab 15 Minuten")
    binary = report["binary"]
    a, b, c = st.columns(3)
    a.metric("Precision", f"{binary['precision']:.1%}")
    b.metric("Recall", f"{binary['recall']:.1%}")
    c.metric("F1-Score", f"{binary['f1']:.1%}")
    st.caption(
        f"Warnschwelle {binary['threshold']:.0%}, anhand der Validierungsdaten gewählt. "
        "Die Immer-pünktlich-Baseline hat hier Recall und F1 von 0."
    )
    with st.expander("Weitere Auswertungen"):
        st.write(
            f"Brier Score (kleiner ist besser): Baseline {report['baseline_brier']:.4f}, "
            f"CatBoost {report['brier']:.4f}."
        )
        st.write("Klassenverteilung im Test")
        st.dataframe(
            pd.DataFrame(
                {
                    "Verspätung": LABELS,
                    "Tatsächlich": report["class_counts"],
                    "Vorhergesagt": report["pred_counts"],
                }
            ),
            hide_index=True,
        )
        st.write("Feature Importance (%)")
        st.bar_chart(
            pd.Series(report["importance"], name="Importance").sort_values(ascending=False)
        )
        st.caption(
            "Feature Importance zeigt, welche Merkmale das Modell nutzt, "
            "nicht deren kausalen Einfluss."
        )


def main():
    import streamlit as st

    st.set_page_config(page_title="Flight Delay Predictor", layout="centered")
    st.title("Flight Delay Predictor")
    st.caption("Historische US-Flugdaten · CatBoost · Prognose vor dem Abflug")
    if not all((MODEL_DIR / name).is_file() for name in ("delay.cbm", "metrics.json")):
        st.error("Modell fehlt. Zuerst ausführen: uv run python -m Code.train_tree")
        st.stop()
    try:
        model, report, routes = st.cache_resource(load_assets)()
    except FileNotFoundError:
        st.error("Jahresdaten fehlen. Bitte data/data_2025.csv in den data-Ordner legen.")
        st.stop()
    forecast, evaluation = st.tabs(["Flugprognose", "Modellbewertung"])
    with forecast:
        show_prediction(st, model, report, routes)
        st.caption(
            "Keine Live-Prognose: Das Modell kennt kein aktuelles Wetter oder Flugplanänderungen. "
            "Wahrscheinlichkeiten sind nicht separat kalibriert; "
            "Datum liefert nur Monat und Kalendertag."
        )
    with evaluation:
        show_evaluation(st, report)


if __name__ == "__main__":
    main()
