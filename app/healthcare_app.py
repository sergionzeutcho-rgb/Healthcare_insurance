"""Local Streamlit dashboard. v2 reporting cohort, original v1 model and archived validation."""
from html import escape
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app import analysis as a, charts
from src.v2 import etl

st.set_page_config(page_title="Insurance charges | Healthcare analysis", layout="wide")
st.html("<style>" + Path(__file__).with_name("dashboard.css").read_text(encoding="utf-8") + "</style>")
PAGES = ["Executive overview", "Data exploration", "Statistical insights",
         "Predictive modelling", "Individual prediction"]


def stamp(*paths):
    return tuple(path.stat().st_mtime_ns for path in paths)


@st.cache_data(show_spinner=False)
def cohort(version):
    return a.load_cohort()


@st.cache_data(show_spinner=False)
def evidence(path, version):
    return pd.read_csv(path, float_precision="round_trip")


def report(path):
    return evidence(path, stamp(path))


@st.cache_resource(show_spinner=False)
def model(version):
    return a.trusted_model()


@st.cache_data(show_spinner=False)
def diagnostics(version, data, reference):
    return a.holdout(data, model(version), reference)


def money(value):
    return f"${value:,.0f}" if value >= 0 else f"−${abs(value):,.0f}"


def table(headers, rows, focus=None):
    def line(tag, values):
        return "".join(f"<{tag}>{escape(str(v))}</{tag}>" for v in values)
    body = "".join(f'<tr class="{"focus" if row[0] == focus else ""}">{line("td", row)}</tr>'
                   for row in rows)
    st.html(f'<div class="scroll"><table class="report"><thead><tr>{line("th", headers)}</tr>'
            f'</thead><tbody>{body}</tbody></table></div>')


def insight(simple, technical):
    st.html(f'<div class="reading"><b>In simple terms</b>{escape(simple)}</div>')
    with st.expander("Technical insight"):
        st.markdown(technical.replace("$", r"\$"))


def chart(figure):
    st.plotly_chart(figure, use_container_width=True, theme=None,
                    config={"displayModeBar": False, "scrollZoom": False, "responsive": True})


def figures(data):
    tiles = "".join(f'<div class="figure"><span>{label}</span><strong>{value}</strong></div>'
                    for label, value in a.summary(data).items())
    st.html(f'<div class="figures">{tiles}</div>')


def title(page, scope, lead):
    st.html(f'<div class="scope">Healthcare insurance &nbsp; / &nbsp; {escape(scope)}</div>'
            f'<h1>{page}</h1><div class="lead">{escape(lead)}</div>')


def overview(data):
    means = a.grouped(data, "smoker")
    gap = means.loc["yes", "mean"] - means.loc["no", "mean"]
    title(PAGES[0], "Full dataset · v2",
          f"Average charges were {money(gap)} higher for smokers than for non-smokers. "
          "The data cannot establish cause.")
    figures(data)
    left, right = st.columns([1.35, 1])
    with left, st.container(border=True):
        st.subheader("Distribution of insurance charges")
        chart(charts.histogram(data, "charges", "Recorded charge (USD)", 2500, 0, 65000, True))
        insight(f"A small number of high charges pull the mean above the median. "
                f"Half of the records have charges below about {money(data.charges.median())}.",
                f"Each bar counts records in a $2,500 interval, split by smoking status. "
                f"Sample skewness is {data.charges.skew():.2f}. Positive skew means the distribution "
                "extends further towards high charges.")
    with right, st.container(border=True):
        st.subheader("Average charge by smoking status")
        chart(charts.bars(["Smokers", "Non-smokers"], means.loc[["yes","no"], "mean"],
                          "Mean charge (USD)", "Smoking status", 160, True, "Smokers"))
        table(["Group", "Records", "Median"], [
            (a.SMOKING[key], f"{means.loc[key,'size']:,}", money(means.loc[key,"median"]))
            for key in ("yes", "no")])
        insight("The gap is substantial. These records cannot tell us how much someone would save by quitting.",
                f"The ratio of sample means is {means.loc['yes','mean']/means.loc['no','mean']:.2f}. "
                "This unadjusted comparison does not account for other differences between the groups.")
    st.subheader("What else stands out?")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Body mass index (BMI)**")
        insight("Charges rise more steeply with BMI among smokers. The same pattern is much weaker among non-smokers.",
                "The statistical insights page compares adjusted BMI slopes. These describe associations within groups.")
    with c2:
        regions = a.grouped(data, "region")
        st.markdown("**Regional differences**")
        insight(f"The largest gap between regional means is {money(regions['mean'].max()-regions['mean'].min())}. "
                "The evidence for a regional difference depends on the test used.",
                "The regional comparison is sensitive to unequal variation in charges. "
                "See Statistical insights for the original and sensitivity tests.")


def reset_filters():
    for key in list(st.session_state):
        if key.startswith("filter_"):
            del st.session_state[key]


def filters(data):
    with st.sidebar:
        st.divider()
        st.subheader("Explore filters")
        st.button("Reset filters", on_click=reset_filters, use_container_width=True)
        ages = st.slider("Age (years)", int(data.age.min()), int(data.age.max()),
                         (int(data.age.min()), int(data.age.max())), key="filter_age")
        bmis = st.slider("BMI (kg/m²)", float(data.bmi.min()), float(data.bmi.max()),
                         (float(data.bmi.min()), float(data.bmi.max())), step=.01, key="filter_bmi")
        chosen = {}
        for field, name in [("smoker", "Smoker status"), ("region", "Region"),
                            ("sex", "Sex"), ("children", "Number of children")]:
            chosen[field] = st.selectbox(name, ["All", *sorted(data[field].unique().tolist())],
                                         format_func=lambda v: str(v).capitalize(), key="filter_"+field)
    return a.select(data, ages, bmis, **chosen)


def exploration(data):
    selected = filters(data)
    n = len(selected)
    title(PAGES[1], "Filtered records · v2",
          f"Showing {n:,} of {len(data):,} records. Sidebar filters apply only to this page.")
    if not n:
        st.warning("No records match these filters. Widen the ranges or reset the filters.")
        st.button("Show all records", on_click=reset_filters)
        return
    if n < 30:
        st.warning("Fewer than 30 records match. A few observations can change these summaries considerably.")
    figures(selected)
    st.download_button(f"Download {n:,} records as CSV", a.export(selected),
                       f"insurance_v2_{n}.csv", "text/csv", type="primary")
    view = st.radio("Explore", ["Charges and people", "Groups and regions", "Relationships", "Data and quality"],
                    horizontal=True, label_visibility="collapsed")
    if view == "Charges and people":
        with st.container(border=True):
            st.subheader("Insurance charge distribution")
            chart(charts.histogram(selected, "charges", "Recorded charge (USD)", 2500, 0, 65000, True))
            insight(f"Selected charges range from {money(selected.charges.min())} to {money(selected.charges.max())}.",
                    "Bars count selected records in fixed $2,500 bands. Keeping the bands fixed makes selections comparable.")
        for col, (field, label, step, start, end) in zip(st.columns(2), [
                ("age", "Age (years)", 5, 18, 68), ("bmi", "BMI (kg/m²)", 2, 15, 55)]):
            with col, st.container(border=True):
                st.subheader("Age distribution" if field == "age" else "Body mass index distribution")
                chart(charts.histogram(selected, field, label, step, start, end))
                unit = "years" if field == "age" else "kg/m²"
                insight(f"The middle value in this selection is {selected[field].median():.1f} {unit}.",
                        f"Each band spans {step} {unit}. The lower limit is included. "
                        "The vertical axis counts records, so the bars add up to the selected total.")
    elif view == "Groups and regions":
        for field, heading in [("region","Region"), ("children","Number of children"), ("smoker","Smoking status")]:
            group = a.grouped(selected,field).sort_values("mean", ascending=False)
            labels = [a.SMOKING.get(k, str(k).capitalize()) for k in group.index]
            with st.container(border=True):
                st.subheader("Average charges by " + heading.lower())
                left, right = st.columns([1.2,1])
                with left:
                    chart(charts.bars(labels, group["mean"], "Mean charge (USD)", heading,
                                      max(170, 45*len(group)+60), True, labels[0] if len(group)>1 else None))
                with right:
                    table([heading, "Records", "Median"], [(label, f"{count:,}", money(median))
                          for label, count, median in zip(labels, group["size"], group["median"])])
                comparison = (f"The highest and lowest averages differ by {money(group['mean'].max()-group['mean'].min())}."
                              if len(group)>1 else "Only one group is present. A comparison needs at least two.")
                insight(comparison, f"Unadjusted group means. The smallest displayed group has "
                        f"{group['size'].min():,} records. Small groups can have unstable averages.")
    elif view == "Relationships":
        variable = st.radio("Compare charges with", ["BMI", "Age"], horizontal=True).lower()
        st.subheader(f"Charges by {variable.upper() if variable=='bmi' else 'age'} and smoking status")
        chart(charts.scatter(selected, variable))
        corr = selected[["age", "bmi", "children", "charges"]].corr()
        r = corr.loc[variable, "charges"]
        message = ("There is too little variation to calculate this relationship."
                   if pd.isna(r) else f"The correlation with charges is {r:+.3f}. "
                   "Values near zero indicate little straight-line association.")
        insight(message, "Pearson correlations range from −1 to +1 and describe linear associations. "
                "A dash means there are too few observations or a variable is constant. No causal effect is inferred.")
        table(["Correlation","Age","BMI","Children","Charges"],
              [(field.title() if field!="bmi" else "BMI", *["—" if pd.isna(v) else f"{v:.3f}" for v in row])
               for field,row in corr.iterrows()])
    else:
        st.subheader("Selected records")
        insight(f"These {n:,} records contain {int(selected.isna().sum().sum())} missing cells and "
                f"{int(selected.duplicated(etl.FIELDS).sum())} duplicate rows.",
                "The full v2 cohort reproduces the original seven fields in order. "
                "It corrects five BMI category labels. This table and the download include three derived fields.")
        st.dataframe(selected, hide_index=True, use_container_width=True, height=340)
        st.caption("Source fields include age in years, recorded sex, BMI in kg/m², children, smoking status, "
                   "region and charges in USD. The parent flag indicates at least one recorded child.")

def statistics(data):
    tests = report(a.STATS)
    def result(section, method, term="charges"):
        return tests[(tests.section==section) & (tests.method==method) & (tests.term==term)].iloc[0]

    gap = result("smoking", "Welch", "charges yes - no")
    title(PAGES[2], "Full dataset · Phase 2 validation",
          "These comparisons use all records. The size of a difference and the strength of evidence answer separate questions.")
    topic = st.radio("Question", ["Smoking status", "BMI and smoking", "Regions"],
                     horizontal=True, label_visibility="collapsed")
    if topic == "Smoking status":
        st.subheader("How large is the difference in mean charges?")
        st.html(f'<div class="result">{money(gap.estimate)}</div>'
                f'<div class="lead">95% confidence interval &nbsp; {money(gap.ci95_low)} to {money(gap.ci95_high)}</div>')
        insight("Smokers had much higher charges on average. The interval shows a plausible range for the difference "
                "under the sampling assumptions. It cannot predict a saving for an individual.",
                f"Two-sided Welch test of independent group means, allowing unequal variances. "
                f"t = {gap.statistic:.2f}, degrees of freedom = {gap.df1:.2f}, p = {gap.p_value:.3g}. "
                "The interval targets the mean difference, smokers minus non-smokers. Independence cannot be verified.")
        with st.container(border=True):
            st.subheader("Spread of charges within each group")
            chart(charts.boxes(data))
            st.caption("The line inside each box marks the median. The box covers the middle half of charges. "
                       "Points beyond the whiskers are unusually distant observations retained in the analysis.")
            table(["Group","Records","Mean","Median","Standard deviation"], [
                (a.SMOKING[k], f"{len(g):,}", money(g.mean()), money(g.median()), money(g.std()))
                for k,g in data.groupby("smoker").charges])
    elif topic == "BMI and smoking":
        st.subheader("Does the relationship with BMI differ between groups?")
        chart(charts.scatter(data))
        common = result("additive","OLS","bmi")
        slopes = tests[(tests.section=="interaction HC3") & (tests.method=="BMI slope")]
        table(["Adjusted charge per BMI unit", "Estimate", "95% interval", "p-value"],
              [(a.SMOKING[r.term.split("=")[1]], money(r.estimate),
                f"{money(r.ci95_low)} to {money(r.ci95_high)}", f"{r.p_value:.3g}") for r in slopes.itertuples()])
        interaction = result("interaction HC3","OLS","bmi_x_smoker")
        insight("The two groups had similar average BMI. Among smokers, higher BMI went with much higher charges. "
                "For non-smokers, the adjusted range includes zero, so the direction is less clear.",
                f"The original regression assumed one BMI slope of {money(common.estimate)} per unit "
                f"(95% interval {money(common.ci95_low)} to {money(common.ci95_high)}). "
                f"The exploratory interaction model estimates the slope difference as {money(interaction.estimate)} "
                f"(p = {interaction.p_value:.3g}), adjusting for age, sex, children and region. "
                "HC3 standard errors allow unequal residual variance. The points show raw observations.")
    else:
        regions = a.grouped(data,"region").sort_values("mean",ascending=False)
        normal = result("region","Classical ANOVA")
        robust = result("region","Welch ANOVA")
        variance = result("region","Brown-Forsythe variance")
        st.subheader("How reliable are the regional differences?")
        chart(charts.bars(regions.index.str.title(), regions["mean"], "Mean charge (USD)", "Region",
                          235, True, regions.index[0].title()))
        table(["Comparison","F statistic","p-value","Below 0.05?"], [
            (label, f"{row.statistic:.3f}", f"{row.p_value:.4f}", "Yes" if row.p_value<.05 else "No")
            for label,row in [("Original ANOVA",normal),("Welch ANOVA",robust)]])
        insight(f"The gap between the highest and lowest averages was {money(regions['mean'].max()-regions['mean'].min())}. "
                "Charges varied more in some regions. Allowing for this changed whether the result met the 5% threshold. "
                "The evidence is sensitive to the method and does not establish that regions are equal.",
                f"ANOVA tests whether all four means are equal. The variance check gave p = {variance.p_value:.4f}. "
                f"The original equal-variance test gave p = {normal.p_value:.4f}, versus {robust.p_value:.4f} for Welch’s test. "
                f"None of the six pairwise Welch comparisons passed the Holm correction for multiple tests "
                f"(smallest adjusted p = {tests.loc[tests.section=='region pairs','p_holm'].min():.4f}).")
    st.caption("A p-value describes how unusual a result this extreme would be if the tested difference were zero, "
               "under the test assumptions. It does not measure the size or importance of a difference.")


def modelling(data):
    comparison = report(a.ML / "model_comparison.csv")
    hold = comparison[comparison["sample"]=="holdout"].set_index("model")
    forest, linear = hold.loc["random_forest"], hold.loc["linear"]
    cv = comparison[comparison["sample"]=="v1_full_oof"].set_index("model")
    title(PAGES[3], "Model v1 · Phase 3 evaluation",
          f"The original Random Forest reduced average absolute error by "
          f"{1-forest.mae_usd/linear.mae_usd:.1%} compared with linear regression on the same {int(forest.n)} test records.")
    st.subheader("Performance on held-out records")
    table(["Model", "Test R²", "MAE", "RMSE", "Mean 5-fold R²"], [
        (label, f"{hold.loc[k,'r2']:.4f}", money(hold.loc[k,"mae_usd"]), money(hold.loc[k,"rmse_usd"]),
         f"{cv.loc[k,'fold_mean_r2']:.4f}") for k,label in a.NAMES.items()], "Random Forest")
    boost = hold.loc["gradient_boosting"]
    insight(f"The forest missed by {money(forest.mae_usd)} on average. Gradient Boosting reduced that by "
            f"only {money(forest.mae_usd-boost.mae_usd)} on this test, but did better when large mistakes carried extra weight.",
            f"MAE is mean absolute error. RMSE is the square root of mean squared error, giving large misses extra weight. "
            f"Both are in USD. R² compares squared error with using the test mean and can be negative. "
            f"These are internal results from a seed-42 80/20 split. The final column averages five unshuffled full-data folds. "
            f"The paired 95% bootstrap interval for the boosting MAE gain was {money(boost.gain_low_vs_random_forest_usd)} "
            f"to {money(boost.gain_high_vs_random_forest_usd)}. It includes zero.")
    st.caption("The original model is highlighted. The other methods were added for comparison. "
               "R² describes variation captured, MAE the average miss and RMSE the penalty for bigger misses. Errors are in USD.")
    view = st.radio("Model evidence", ["Prediction errors", "Error distribution", "Subgroups",
                                       "Feature importance", "Cross-validation"],
                    horizontal=True, label_visibility="collapsed")
    if view in ("Prediction errors", "Error distribution"):
        observed = diagnostics(stamp(a.MODEL), data, hold.loc["saved_v1"])
    if view == "Prediction errors":
        for col, residual in zip(st.columns(2), [False, True]):
            with col, st.container(border=True):
                st.subheader("Residuals by predicted charge" if residual else "Actual and predicted charges")
                chart(charts.diagnostic(observed, residual))
                st.caption("Above zero, the model estimated too little. Below zero, it estimated too much."
                           if residual else "The dashed line marks a perfect prediction. Points above it are overestimates.")
        insight(f"{int(forest.abs_over_10000)} predictions missed by more than $10,000. "
                f"The largest miss was {money(forest.max_abs_usd)}. Future mistakes could be larger.",
                f"Residual = actual minus predicted charge. The median residual was {money(forest.median_residual_usd)}. "
                f"The 95th percentile of absolute error was {money(forest.p95_abs_usd)}. "
                "Signed errors can cancel. Their mean cannot establish calibration or fairness.")
    elif view == "Error distribution":
        st.subheader("How far did the Random Forest miss?")
        chart(charts.histogram(observed, "residual", "Actual minus predicted charge (USD)",
                               2000, -20000, 20000))
        insight(f"Half the predictions were within about {money(forest.median_abs_usd)} of the actual charge. "
                "There were some large underestimates on the right of the chart.",
                f"Each $2,000 band counts signed errors on the same {int(forest.n)} holdout records. "
                f"Negative values are overestimates. Sample skewness was {observed.residual.skew():.2f}. "
                "The median absolute error describes a typical miss. It is less sensitive to extreme errors than MAE.")
    elif view == "Subgroups":
        label = st.selectbox("Compare groups", ["Smoking status","Age band","BMI category"])
        group = {"Smoking status":"smoker","Age band":"age_years","BMI category":"bmi"}[label]
        groups = report(a.ML / "subgroup_performance.csv")
        sub = groups[(groups.model=="random_forest") & (groups["sample"]=="v1_full_oof") & (groups.grouping==group)]
        names = [a.SMOKING.get(v, v.capitalize()) for v in sub.level]
        table([label, "Records", "R²","MAE","RMSE"],[(name,f"{r.n:,}",f"{r.r2:.3f}",money(r.mae_usd),
              money(r.rmse_usd)) for name,r in zip(names,sub.itertuples())])
        if sub.small_group.any():
            st.warning("The smallest group has fewer than 30 records. Its result can change sharply with a few observations.")
        insight(f"The average miss ranged from {money(sub.mae_usd.min())} to {money(sub.mae_usd.max())} across these groups. "
                "The model does not perform equally well for everyone.",
                "Random Forest errors use all five folds pooled. Each record was predicted by a fit excluding it. "
                "R² uses each group’s own spread. These descriptive differences do not establish bias or fairness.")
    elif view == "Feature importance":
        importance = report(a.ML / "feature_importance.csv")
        selected = importance[importance.model=="random_forest"].sort_values("mean_mae_increase_usd",ascending=False)
        table(["Input","Increase in MAE","Shuffle SD"], [
            ("BMI" if row.feature=="bmi" else row.feature.capitalize(), money(row.mean_mae_increase_usd),
             money(row.sd_mae_increase_usd)) for row in selected.itertuples()])
        insight("Mixing up smoking status made the forest’s predictions much worse. "
                "This shows how much the model relies on that information. It cannot tell us the savings from quitting.",
                "Each raw input was permuted 20 times in the holdout before encoding. "
                "SD measures variation across shuffles. A small negative change can occur by chance.")
    else:
        folds = report(a.ML / "cross_validation_results.csv")
        subset = folds[(folds.model=="random_forest") & (folds.scheme=="v1_full")]
        table(["Forest fold", "Test records","R²","MAE","RMSE"],[
            (r.fold,r.n,f"{r.r2:.4f}",money(r.mae_usd),money(r.rmse_usd)) for r in subset.itertuples()])
        insight("The original test result was more favourable than the average across five splits. "
                "These checks reuse the same source, so we still need data from elsewhere.",
                f"Mean fold R² = {subset.r2.mean():.4f}, fold SD = {subset.r2.std(ddof=0):.4f}. "
                "Training samples overlap. The standard deviation is not a confidence interval.")
    st.download_button("Download model comparison", a.export(comparison), "model_comparison.csv", "text/csv")

def prediction(data):
    title(PAGES[4], "Random Forest · v1", "Try a hypothetical profile to see how the original model estimates a charge.")
    st.info("Historical estimate only. This is not an insurance quote, a premium or a guarantee. Use fictional details.")
    predictor = model(stamp(a.MODEL))
    with st.container(border=True):
        st.subheader("Profile details")
        left, right = st.columns(2)
        with left:
            age = st.slider("Age (years)", int(data.age.min()), int(data.age.max()), 30)
            bmi = st.slider("Body mass index (kg/m²)", float(data.bmi.min()), float(data.bmi.max()), 25.0, .01)
            children = st.selectbox("Number of children", sorted(data.children.unique().tolist()))
        with right:
            sex = st.selectbox("Sex", ["female","male"], format_func=str.capitalize)
            smoker = st.selectbox("Smoker status", ["no","yes"], format_func=str.capitalize)
            region = st.selectbox("Region", sorted(data.region.unique()), format_func=str.capitalize)
        calculate = st.button("Estimate charge", type="primary")
    if calculate:
        profile = dict(age=age, bmi=bmi, children=children, sex=sex, smoker=smoker, region=region)
        estimate, alternate = a.predictions(predictor, profile)
        st.subheader("Estimated charge")
        st.html(f'<div class="result">{money(estimate)}</div>')
        difference = estimate - data.charges.mean()
        st.caption((f"Dataset mean {money(data.charges.mean())} · Median {money(data.charges.median())} · "
                    f"Estimate minus mean {money(difference)}").replace("$", r"\$"))
        with st.expander("Compare profiles and view similar records"):
            other = "non-smoker" if smoker=="yes" else "smoker"
            st.write(f"The same inputs with {other} status give an estimate of {money(alternate)}. "
                     "This compares two profiles. It cannot estimate what would happen after quitting smoking.")
            similar = data[data.smoker.eq(smoker) & data.age.between(age-5, age+5)]
            st.caption("Up to five examples in file order, matched only on smoking status and age within five years.")
            if similar.empty:
                st.write("No examples match those criteria.")
            else:
                st.dataframe(similar[etl.FIELDS].head(), hide_index=True, use_container_width=True)
    performance = report(a.ML / "model_comparison.csv")
    row = performance[performance.model=="saved_v1"].iloc[0]
    insight(f"The model missed by {money(row.mae_usd)} on average in testing. An individual estimate can be much further out.",
            f"The 400-tree forest used six predictors. The largest observed absolute error was {money(row.max_abs_usd)}. "
            "No individual prediction interval is available. Medical history, timing and coverage are unknown.")


with st.sidebar:
    st.html('<div class="identity"><div>Healthcare insurance<span>Charge analysis</span></div></div>')
    page = st.radio("Report sections", PAGES, key="section", label_visibility="collapsed")
    if page != PAGES[1]:
        st.divider()
        st.caption("Data and scope")
        st.markdown("**Validated dataset · v2**  \nOriginal prediction model · v1  \nAmounts in US dollars (USD)")
        with st.expander("About the data"):
            st.write("The project uses the Healthcare Insurance CSV sourced via Kaggle. "
                     "One repeated row was removed. Five BMI labels were corrected in v2. "
                     "The original fields and order are unchanged. The sampling method and charge period are unknown.")

try:
    data = cohort(stamp(etl.RAW, etl.HISTORICAL, etl.EVIDENCE))
    [overview, exploration, statistics, modelling, prediction][PAGES.index(page)](data)
except (OSError, ValueError, KeyError, IndexError, EOFError, ImportError):
    st.error("This view could not be verified. Check the dataset, validation reports and original model files. "
             "No substitute results have been displayed.")
