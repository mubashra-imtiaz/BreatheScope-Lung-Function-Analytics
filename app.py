pred_bas = float(res["basic"]["pipeline"].predict(row[["age", "sex", "height", "weight"]])[0])
        k1, k2, k3 = st.columns(3)
        with k1:
            kpi_card("Extended Prediction", f"{pred_ext:,.0f} mL")
        with k2:
            kpi_card("Basic Prediction", f"{pred_bas:,.0f} mL")
        with k3:
            kpi_card("Difference (Ext − Basic)", f"{pred_ext - pred_bas:+,.0f} mL")


def page_downloads(df: pd.DataFrame) -> None:
    hero_banner(
        "Export Artifacts",
        "Downloads",
        "Export your currently filtered cohort CSV or a JSON summary of model evaluation metrics.",
    )
    c1, c2 = st.columns(2)
    with c1:
        st.download_button(
            "Download filtered dataset (CSV)",
            data=df.to_csv(index=False),
            file_name="breathescope_filtered_nhanes.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with c2:
        res = st.session_state.get("latest_model_results")
        payload = {"filtered_rows": len(df)}
        if res is not None:
            payload["basic"] = {k: res["basic"][k] for k in ("mae", "rmse", "r2", "cv_mean", "cv_std")}
            payload["extended"] = {k: res["extended"][k] for k in ("mae", "rmse", "r2", "cv_mean", "cv_std")}
        st.download_button(
            "Download evaluation summary (JSON)",
            data=json.dumps(payload, indent=2),
            file_name="breathescope_metrics.json",
            mime="application/json",
            use_container_width=True,
        )


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------
def main() -> None:
    inject_theme()

    if "raw_df" not in st.session_state and DEFAULT_DATA_PATH.exists():
        try:
            loaded_df, audit = load_dataset_adapter(DEFAULT_DATA_PATH)
            st.session_state["raw_df"] = loaded_df
            st.session_state["audit_log"] = audit
            st.session_state["data_source"] = "Default"
            st.session_state["file_name"] = DEFAULT_DATA_PATH.name
        except Exception as err:
            logger.error(f"Auto-load failed: {err}")

    raw_df = st.session_state.get("raw_df")
    page = render_sidebar(raw_df)
    filtered_df = apply_global_filters(raw_df) if raw_df is not None else pd.DataFrame()

    if page == "Overview":
        page_overview(filtered_df)
    elif page == "Data Upload and Quality":
        page_upload(raw_df)
    elif page == "Smoking-Group Exploration":
        page_exploration(filtered_df)
    elif page == "Model Results":
        page_model_results(filtered_df)
    elif page == "Prediction":
        page_prediction(filtered_df)
    elif page == "Downloads":
        page_downloads(filtered_df)


if __name__ == "__main__":
    main()
