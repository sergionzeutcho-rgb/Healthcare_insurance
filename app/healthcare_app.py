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


def insight(read, shows, caution, technical):
    """Three plain-English steps for everyone, then labelled detail for statisticians."""
    steps = [("How to read it", read), ("What it shows", shows), ("What to be careful about", caution)]
    st.html('<div class="reading"><b>In simple terms</b><dl>'
            + "".join(f"<div><dt>{name}</dt><dd>{escape(text)}</dd></div>" for name, text in steps if text)
            + "</dl></div>")
    with st.expander("Technical insight"):
        st.markdown("\n".join(f"- **{name}.** {text}" for name, text in technical).replace("$", r"\$"))


def questions(*pairs):
    st.subheader("Questions you may have")
    for question, answer in pairs:
        with st.expander(question):
            st.markdown(answer.replace("$", r"\$"))


def explained(row):
    """R² recovered from the reported overall F test of a regression."""
    return row.statistic*row.df1 / (row.statistic*row.df1 + row.df2)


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
    people = data.groupby("smoker")[["age", "bmi"]].mean()
    tests = report(a.STATS)
    adjusted = tests[(tests.section=="additive HC3") & (tests.term=="smoker_yes")].iloc[0]
    gap = means.loc["yes", "mean"] - means.loc["no", "mean"]
    title(PAGES[0], "Full dataset · v2",
          f"Average charges were {money(gap)} higher for smokers than for non-smokers. "
          "The data cannot establish cause.")
    figures(data)
    left, right = st.columns([1.35, 1])
    with left, st.container(border=True):
        st.subheader("Distribution of insurance charges")
        chart(charts.histogram(data, "charges", "Recorded charge (USD)", 2500, 0, 65000, True))
        insight("Each bar counts the records in one price band. A taller bar means more records. "
                "The two colours separate smokers from non-smokers.",
                f"Most charges are fairly low and a few are very high. Half of the records are below about "
                f"{money(data.charges.median())}. The average is higher, at {money(data.charges.mean())}, "
                "because the few very high charges pull it up.",
                "The average alone can mislead here. The median, which is the middle value, is closer to a typical record.",
                [("Method", "Counts per $2,500 band, lower limit included, stacked by smoking status."),
                 ("Result", f"Right-skewed distribution. Sample skewness is {data.charges.skew():.2f}."),
                 ("Consequence", f"Means are reported with medians. The group sizes ({means.loc['yes','size']:,} and "
                  f"{means.loc['no','size']:,}) are large enough for the comparison of means to tolerate this skew."),
                 ("Limits", "The sampling method and charge period are unknown. The shape describes this dataset, "
                  "not a wider population.")])
    with right, st.container(border=True):
        st.subheader("Average charge by smoking status")
        chart(charts.bars(["Smokers", "Non-smokers"], means.loc[["yes","no"], "mean"],
                          "Mean charge (USD)", "Smoking status", 160, True, "Smokers"))
        table(["Group", "Records", "Median"], [
            (a.SMOKING[key], f"{means.loc[key,'size']:,}", money(means.loc[key,"median"]))
            for key in ("yes", "no")])
        ratio = means.loc["yes","mean"] / means.loc["no","mean"]
        insight("Each bar is the average charge for one group. Both start at zero, so their lengths compare fairly.",
                f"The average charge was about {ratio:.1f} times as high for smokers. "
                f"Smokers make up {data.smoker.eq('yes').mean():.1%} of the records.",
                "The two go together, but this does not prove that smoking caused the whole gap. "
                "It cannot say how much a person would save by quitting.",
                [("Method", f"Unadjusted difference in means, {money(gap)}. Ratio of means {ratio:.2f}."),
                 ("Adjusted result", f"With age, BMI, children, sex and region held constant, the original regression "
                  f"gives {money(adjusted.estimate)} (95% HC3 interval {money(adjusted.ci95_low)} to "
                  f"{money(adjusted.ci95_high)}). The recorded variables do not explain the gap away."),
                 ("Limits", "Observational data. Medical history, income and level of cover are not recorded, "
                  "so confounding remains possible.")])
    st.subheader("What else stands out?")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Body mass index (BMI)**")
        insight(None,
                "BMI compares a person's weight with their height. Among smokers, higher BMI goes with much higher charges. "
                "Among non-smokers, there is little change.",
                "This pattern was found while exploring the data. It should be checked on new records.",
                [("Where to look", "Statistical insights, BMI and smoking, gives the adjusted slope and interval for each group."),
                 ("Status", "Exploratory interaction. The slopes describe associations within groups.")])
    with c2:
        regions = a.grouped(data, "region")
        st.markdown("**Regional differences**")
        insight(None,
                f"The highest and lowest regional averages differ by "
                f"{money(regions['mean'].max()-regions['mean'].min())}. That is small beside the smoking gap.",
                "Two reasonable tests disagree about this difference, so it is treated as uncertain.",
                [("Where to look", "Statistical insights, Regions, shows both tests and explains why they disagree."),
                 ("Reason", "The spread of charges differs between regions, which the original test assumed was equal.")])
    questions(
        ("Does this prove that smoking causes higher charges?",
         "No. It shows that smokers in these records had much higher charges. To show cause, we would need data "
         "collected for that purpose, for example following people over time and recording their health."),
        ("Could the gap exist because smokers are older or have a higher BMI?",
         f"The records do not suggest this. Average age is {people.loc['yes','age']:.1f} years for smokers and "
         f"{people.loc['no','age']:.1f} for non-smokers. Average BMI is {people.loc['yes','bmi']:.1f} in both groups. "
         f"After allowing for all the recorded characteristics, the gap is still {money(adjusted.estimate)}."),
        ("Where does the data come from?",
         f"A healthcare insurance file published on Kaggle. One repeated row was removed, which leaves {len(data):,} records. "
         "No values are missing. The file does not say how the records were collected or which years they cover."),
        ("Do these results apply to the UK?",
         "We cannot assume so. The charges are in US dollars and the regions are not UK regions. "
         "The results describe these records only."))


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
            insight("Each bar counts the selected records in one price band. The bands stay the same when you filter, "
                    "so you can compare one selection with another.",
                    f"Charges run from {money(selected.charges.min())} to {money(selected.charges.max())}. "
                    f"The middle value is {money(selected.charges.median())} and the average is {money(selected.charges.mean())}.",
                    "The filters change who is included. A pattern in a small selection may be chance.",
                    [("Method", "Counts per fixed $2,500 band, lower limit included, stacked by smoking status."),
                     ("Spread", "Too few records to describe the spread." if n < 3 else
                      f"Standard deviation {money(selected.charges.std())}. Skewness {selected.charges.skew():.2f}."),
                     ("Limits", "Descriptive only. No test is run on filtered records, because choosing groups after "
                      "seeing the data makes chance findings more likely.")])
        for col, (field, label, step, start, end) in zip(st.columns(2), [
                ("age", "Age (years)", 5, 18, 68), ("bmi", "BMI (kg/m²)", 2, 15, 55)]):
            with col, st.container(border=True):
                st.subheader("Age distribution" if field == "age" else "Body mass index distribution")
                chart(charts.histogram(selected, field, label, step, start, end))
                unit = "years" if field == "age" else "kg/m²"
                low, middle, high = selected[field].quantile([.25, .5, .75])
                insight("Each bar counts the records in one age band." if field == "age" else
                        "BMI compares weight with height. Each bar counts the records in one BMI band.",
                        f"The middle value is {middle:.1f} {unit}. Half of the records are between {low:.1f} and {high:.1f}."
                        + ("" if field == "age" else
                           f" {selected.bmi.ge(30).mean():.0%} have a BMI of 30 or more, the range labelled obese."),
                        "This describes who is in the data. It does not describe the general population." if field == "age" else
                        "BMI is a simple screening measure. It does not measure a person's health.",
                        [("Method", f"Bands of {step} {unit}, lower limit included. The bars add up to the selected total."),
                         ("Middle half", "The range quoted above is the interquartile range, from the 25th to the 75th percentile.")])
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
                if field == "children":
                    labels = ["1 child" if k == 1 else f"{k} children" for k in group.index]
                comparison = (f"Highest average: {labels[0]}, {money(group['mean'].iloc[0])}. "
                              f"Lowest: {labels[-1]}, {money(group['mean'].iloc[-1])}. "
                              f"The gap is {money(group['mean'].iloc[0]-group['mean'].iloc[-1])}."
                              if len(group)>1 else "Only one group is present. A comparison needs at least two.")
                insight("Each bar is the average charge for one group. The table adds the number of records and the middle value.",
                        comparison,
                        f"The smallest group has {group['size'].min():,} records. "
                        "In a small group, one very high charge can move the average a lot.",
                        [("Method", "Unadjusted group means and medians, sorted by mean. No other variable is held constant."),
                         ("Inference", "No test is run here. Formal tests of smoking status and region use the full dataset "
                          "in Statistical insights. The number of children is not tested as a separate group comparison.")])
    elif view == "Relationships":
        variable = st.radio("Compare charges with", ["BMI", "Age"], horizontal=True).lower()
        st.subheader(f"Charges by {variable.upper() if variable=='bmi' else 'age'} and smoking status")
        chart(charts.scatter(selected, variable))
        corr = selected[["age", "bmi", "children", "charges"]].corr()
        r = corr.loc[variable, "charges"]
        name = "BMI" if variable == "bmi" else "age"
        size = "very weak" if abs(r) < .1 else "weak" if abs(r) < .3 else "moderate" if abs(r) < .5 else "strong"
        within = [(a.SMOKING[k], g[variable].corr(g.charges)) for k, g in selected.groupby("smoker") if len(g) > 2]
        within = ", ".join(f"{label} {value:+.3f}" for label, value in within if pd.notna(value))
        rank = selected[variable].rank().corr(selected.charges.rank()) if n > 2 else np.nan
        insight(f"Each dot is one record. Further right means a higher {name}. Higher up means a higher charge.",
                "There is too little variation to calculate this relationship." if pd.isna(r) else
                f"The correlation between {name} and charges is {r:+.3f}, which is {size}. "
                "A correlation runs from −1 to +1. Zero means no straight-line pattern.",
                "One number can hide different patterns inside the groups, so look at the two colours separately. "
                "A correlation does not show that one thing causes the other.",
                [("Method", "Pearson correlation, which measures straight-line association and is sensitive to extreme values."),
                 ("Rank check", "Not available for this selection." if pd.isna(rank) else
                  f"Spearman rank correlation {rank:+.3f}. It is less affected by extreme charges."),
                 ("Within groups", (within or "Not available for this selection") + " (Pearson)."),
                 ("Wording", "Very weak is below 0.1, weak below 0.3, moderate below 0.5 and strong from 0.5. "
                  "These cut-offs are a rough guide."),
                 ("Table", "A dash means there are too few records or a value never changes.")])
        table(["Correlation","Age","BMI","Children","Charges"],
              [(field.title() if field!="bmi" else "BMI", *["—" if pd.isna(v) else f"{v:.3f}" for v in row])
               for field,row in corr.iterrows()])
    else:
        st.subheader("Selected records")
        insight("Each row is one record. You can sort a column by selecting its heading.",
                f"These {n:,} records contain {int(selected.isna().sum().sum())} missing cells and "
                f"{int(selected.duplicated(etl.FIELDS).sum())} repeated rows.",
                "Complete data is not always accurate data. The original source of each value cannot be checked.",
                [("Cleaning", "One exact duplicate was removed. The seven original fields and their order are unchanged."),
                 ("Correction", "Version 2 corrected five BMI labels at the category boundaries. No BMI value changed."),
                 ("Added fields", "Age group, BMI category and parent status are derived. They also appear in the download.")])
        st.dataframe(selected, hide_index=True, use_container_width=True, height=340)
        st.caption("Source fields include age in years, recorded sex, BMI in kg/m², children, smoking status, "
                   "region and charges in USD. The parent flag indicates at least one recorded child.")
    questions(
        ("Why show both the average and the median?",
         "A few very high charges pull the average up. The median is the middle value, so it is a better guide to a typical "
         "record. A large difference between them tells you that the charges are uneven."),
        ("Can I trust a result from a small selection?",
         "Treat it as a hint, not a finding. With few records, one unusual charge can change the average. "
         "The page shows a warning when fewer than 30 records match."),
        ("Do the filters change the statistical tests or the model?",
         "No. They only change this page. The tests and the model results always use their full, fixed set of records."))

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
        spread = data.groupby("smoker").charges.std()
        variance = result("smoking", "Brown-Forsythe variance")
        adjusted = result("additive HC3", "OLS", "smoker_yes")
        insight("The large figure is the gap between the two average charges. The range below it, called a 95% confidence "
                "interval, shows how precisely the data measures that gap.",
                f"Smokers had higher charges by {money(gap.estimate)} on average. Even the lowest value in the range, "
                f"{money(gap.ci95_low)}, is a large gap. Chance alone is a very unlikely explanation.",
                "This is a strong link, not proof of cause. It compares groups, so it cannot predict what one person would save.",
                [("Method", "Two-sided Welch t-test of independent means, smokers minus non-smokers."),
                 ("Why Welch", f"Spread is unequal: standard deviations {money(spread['yes'])} and {money(spread['no'])}, "
                  f"Brown–Forsythe p = {variance.p_value:.2g}. Welch does not assume equal variances."),
                 ("Result", f"t = {gap.statistic:.2f}, degrees of freedom = {gap.df1:.2f}, p = {gap.p_value:.3g}, "
                  "usually reported as p < 0.001."),
                 ("Interval", "If sampling were repeated many times, about 95% of intervals built this way would contain the true difference."),
                 ("Robustness", f"The regression adjusted for age, BMI, children, sex and region gives {money(adjusted.estimate)} "
                  f"(95% HC3 interval {money(adjusted.ci95_low)} to {money(adjusted.ci95_high)})."),
                 ("Assumptions", "Charges are skewed, but both groups are large. Independence between records cannot be verified.")])
        with st.container(border=True):
            st.subheader("Spread of charges within each group")
            chart(charts.boxes(data))
            middle = data.groupby("smoker").charges.median()
            top = data.loc[data.smoker.eq("no"), "charges"].max()
            insight("The line inside each box is the middle value. The box holds the middle half of the group. "
                    "Separate dots are records far from the rest.",
                    f"The middle charge is {money(middle['yes'])} for smokers and {money(middle['no'])} for non-smokers, "
                    "so the gap is not created by a few extreme records.",
                    f"The groups overlap. One non-smoker had a charge of {money(top)}. "
                    "An average describes a group, not every person in it.",
                    [("Method", "Quartiles use linear interpolation. Whiskers reach the furthest record within 1.5 times the interquartile range."),
                     ("Outliers", "Distant records were kept. Nothing in the data shows that they are errors.")])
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
        slope = slopes.set_index("term")
        yes, no = slope.loc["smoker=yes"], slope.loc["smoker=no"]
        raw = result("smoker=no", "Pearson", "bmi vs charges")
        fits = [explained(result(name, "OLS overall", "all slopes")) for name in ("additive", "interaction")]
        checks = [result(name, "Koenker-Breusch-Pagan", "variance").p_value for name in ("additive", "interaction")]
        insight("BMI compares weight with height. Each dot is one record. The table shows how much the average charge changes "
                "for one extra BMI unit, comparing people with the same age, sex, number of children and region.",
                f"Among smokers, each extra BMI unit goes with about {money(yes.estimate)} more. Among non-smokers, "
                f"the figure is {money(no.estimate)}. Its range includes zero, so there is no clear pattern.",
                "BMI and smoking go together with higher charges here, but this does not prove that either is the cause. "
                "The finding came from exploring the data and needs checking on new records.",
                [("Model", "Ordinary least squares with a BMI by smoking interaction, adjusted for age, sex, children and region."),
                 ("Result", f"Slope difference {money(interaction.estimate)} per BMI unit (95% interval "
                  f"{money(interaction.ci95_low)} to {money(interaction.ci95_high)}, p = {interaction.p_value:.3g})."),
                 ("Compared with the original", f"One shared slope of {money(common.estimate)} (95% interval "
                  f"{money(common.ci95_low)} to {money(common.ci95_high)}). In-sample R² rises from {fits[0]:.3f} to {fits[1]:.3f}."),
                 ("Assumptions", f"Breusch–Pagan p = {checks[0]:.2g} for the original model and {checks[1]:.2f} with the interaction. "
                  "HC3 standard errors allow for unequal variance. Residuals are not normal in either model, "
                  "so the intervals rely on the large sample."),
                 ("Non-smokers", f"The unadjusted correlation is small but not zero (r = {raw.estimate:.3f}, p = {raw.p_value:.3f}). "
                  "The adjusted slope cannot be distinguished from zero."),
                 ("Limits", "Exploratory. The smoker charges appear to step up near a BMI of 30, so a straight line is a "
                  "simplification. The dots are raw records and the slopes are adjusted.")])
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
        spread = data.groupby("region").charges.std().sort_values()
        joint = [result(name, "joint region", "region indicators").p_value for name in ("additive HC3", "interaction HC3")]
        insight("The bars are regional averages. Both tests ask the same question: could gaps like these appear by chance if the "
                "regions really had the same average? A small p-value means that chance is a less convincing explanation. "
                "The usual limit is 0.05.",
                f"The largest gap is {money(regions['mean'].max()-regions['mean'].min())}. The original test falls just below "
                "the limit and the second falls just above it. The second test suits this data better, because "
                "charges vary more in some regions than in others.",
                "The fair conclusion is that the evidence is not strong enough to say the regions differ. "
                "This is not proof that they are the same.",
                [("Method", "One-way ANOVA of four means, then Welch ANOVA, which does not assume equal variances."),
                 ("Assumption check", f"Brown–Forsythe p = {variance.p_value:.4f}, so equal variance is rejected. Standard deviations run "
                  f"from {money(spread.iloc[0])} ({spread.index[0].title()}) to {money(spread.iloc[-1])} ({spread.index[-1].title()})."),
                 ("Result", f"Classical F({normal.df1:.0f}, {normal.df2:.0f}) = {normal.statistic:.2f}, p = {normal.p_value:.4f}. "
                  f"Welch F({robust.df1:.0f}, {robust.df2:.1f}) = {robust.statistic:.2f}, p = {robust.p_value:.4f}."),
                 ("Size of effect", f"Region accounts for {explained(normal):.1%} of the variation in charges (eta squared)."),
                 ("Pairs", "Six Welch comparisons with a Holm correction. No pair passes. The smallest adjusted p is "
                  f"{tests.loc[tests.section=='region pairs','p_holm'].min():.4f}."),
                 ("Adjusted models", f"The joint region test gives p = {joint[0]:.3f} in the original regression and p = {joint[1]:.3f} in "
                  "the exploratory interaction model. The regional evidence therefore depends on the model as well as the test.")])
    questions(
        ("What is a p-value?",
         "It says how surprising the data would be if there were really no difference. A small value means the data would be "
         "very surprising. It is not the probability that the result is wrong, and it does not measure how big the difference is."),
        ("Does statistically significant mean important?",
         "No. Significant means that chance is an unlikely explanation. Important depends on the size of the difference. "
         f"The smoking gap is both: it is very unlikely to be chance, and it is large at {money(gap.estimate)}."),
        ("Why use 5% as the limit?",
         "It is a common convention, not a law. A result just below 5% and a result just above it are almost the same evidence. "
         "That is why the regional result is called uncertain instead of being given a yes or no."),
        ("Why run a test instead of comparing the averages?",
         "Two groups almost never have exactly the same average, even when nothing is going on. A test compares the gap with "
         "the normal variation between records, to judge whether chance could explain it."))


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
    insight("Each row is one way of estimating charges, tested on records it did not learn from. MAE is the average miss in "
            "dollars. RMSE is also in dollars, but big misses count more. For both, smaller is better. R² shows how much of the "
            "variation the model captures. A perfect score is 1, and always guessing the average scores about 0.",
            f"The Random Forest missed by {money(forest.mae_usd)} on average, against {money(linear.mae_usd)} for linear regression. "
            f"Gradient Boosting was only {money(forest.mae_usd-boost.mae_usd)} better on the average miss, "
            "but it handled big misses better.",
            f"R² is not a percentage of correct answers. An average miss of {money(forest.mae_usd)} is also large beside "
            f"a middle charge of {money(data.charges.median())}.",
            [("Design", f"80/20 split with seed 42, giving {int(forest.n)} test records. All models share the same split and six inputs. "
              "Training mean is the baseline that always predicts the average."),
             ("Forest and linear", f"Paired 95% bootstrap interval for the MAE reduction: {money(forest.gain_low_vs_linear_usd)} "
              f"to {money(forest.gain_high_vs_linear_usd)}."),
             ("Boosting and forest", f"The same interval is {money(boost.gain_low_vs_random_forest_usd)} to "
              f"{money(boost.gain_high_vs_random_forest_usd)}. It includes zero, so neither is shown to have the lower MAE."),
             ("Five-fold R²", "Average of five unshuffled folds of the full dataset. It is lower than the single test result for every "
              "model except the baseline."),
             ("Limits", "The test records had been inspected earlier in the project, so these are internal results. "
              "There is no external or time-based test.")])
    st.caption("The original model is highlighted. The other methods were added for comparison.")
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
        large = observed.residual[observed.residual.abs() > 10000]
        insight("Each dot is one test record. On the left, dots on the dashed line are perfect estimates. "
                "On the right, the same misses are shown around zero.",
                f"Most dots are close to the line. {len(large)} of {len(observed)} estimates missed by more than $10,000, "
                f"and {int((large > 0).sum())} of those were too low.",
                f"The largest miss was {money(forest.max_abs_usd)}. Future mistakes could be larger, "
                "so one estimate should not be used on its own to make a decision.",
                [("Definition", "Residual = actual minus predicted charge. A positive value is an underestimate."),
                 ("Centre", f"Mean residual {money(forest.mean_residual_usd)}, median {money(forest.median_residual_usd)}. "
                  "The model slightly overestimates typical records and badly underestimates a few expensive ones."),
                 ("Tail", f"95th percentile of absolute error {money(forest.p95_abs_usd)}. The largest 1% of errors make up "
                  f"{forest.top_1pct_sse_share:.0%} of the squared error."),
                 ("Likely reason", "The inputs contain no medical history. This is a plausible explanation, not a tested one."),
                 ("Limits", "Errors in opposite directions cancel, so a mean near zero does not establish calibration or fairness.")])
    elif view == "Error distribution":
        st.subheader("How far did the Random Forest miss?")
        chart(charts.histogram(observed, "residual", "Actual minus predicted charge (USD)",
                               2000, -20000, 20000))
        insight("Each bar counts the estimates that missed by a similar amount. The centre is zero, meaning no error. "
                "Bars on the right are estimates that were too low.",
                f"Half of the estimates were within about {money(forest.median_abs_usd)} of the actual charge. "
                f"The average miss is higher, at {money(forest.mae_usd)}, because of a few very large ones.",
                "The model is often close but sometimes far out, and it gives no warning when that happens.",
                [("Method", f"Signed errors on the same {int(forest.n)} test records, in $2,000 bands. Negative values are overestimates."),
                 ("Result", f"Sample skewness {observed.residual.skew():.2f}, with a long tail of underestimates."),
                 ("Choice of measure", "The median absolute error describes a typical miss. MAE and RMSE are more sensitive to extreme errors.")])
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
        best, worst = names[sub.mae_usd.to_numpy().argmin()], names[sub.mae_usd.to_numpy().argmax()]
        insight("Each row measures the same model on one group of people. Compare the MAE column, which is the average miss in dollars.",
                f"The average miss was lowest for {best.lower()} ({money(sub.mae_usd.min())}) and highest for {worst.lower()} ({money(sub.mae_usd.max())}). "
                "The model does not work equally well for everyone.",
                "This table alone cannot show whether the model is fair. That would need a clear definition of fairness and more data.",
                [("Method", "Out-of-fold errors from five folds, pooled. Each record was predicted by a fit that excluded it."),
                 ("Reading R²", "R² depends on the spread of charges inside each group. A group can have a low R² and still have a "
                  "similar average miss, so compare MAE first."),
                 ("Limits", "Descriptive differences without intervals. They do not establish bias or fairness.")])
    elif view == "Feature importance":
        importance = report(a.ML / "feature_importance.csv")
        selected = importance[importance.model=="random_forest"].sort_values("mean_mae_increase_usd",ascending=False)
        table(["Input","Increase in MAE","Shuffle SD"], [
            ("BMI" if row.feature=="bmi" else row.feature.capitalize(), money(row.mean_mae_increase_usd),
             money(row.sd_mae_increase_usd)) for row in selected.itertuples()])
        ranked = [{"bmi": "BMI", "smoker": "smoking status"}.get(f, f) for f in selected.feature]
        insight("We mix up one piece of information at a time, so that it becomes useless, and see how much worse the estimates get. "
                "A bigger number means that the model relies on it more.",
                f"The model relies most on {ranked[0]}, then {ranked[1]} and {ranked[2]}. "
                f"Without {ranked[0]}, the average miss grows by {money(selected.mean_mae_increase_usd.iloc[0])}.",
                "This explains the model, not real life. It does not show what causes high charges, or what would happen if someone quit smoking.",
                [("Method", "Permutation importance on the test records. Each raw input was shuffled 20 times before encoding."),
                 ("Shuffle SD", "Variation between shuffles. It is not a confidence interval."),
                 ("Small values", "A small negative value means that shuffling made no useful difference."),
                 ("Limits", "Importance is specific to this model and test sample. Related inputs can share importance.")])
    else:
        folds = report(a.ML / "cross_validation_results.csv")
        subset = folds[(folds.model=="random_forest") & (folds.scheme=="v1_full")]
        table(["Forest fold", "Test records","R²","MAE","RMSE"],[
            (r.fold,r.n,f"{r.r2:.4f}",money(r.mae_usd),money(r.rmse_usd)) for r in subset.itertuples()])
        insight("The data is cut into five parts. Each part takes one turn as the test while the model learns from the other four. "
                "This shows whether one good result was luck.",
                f"R² ranged from {subset.r2.min():.2f} to {subset.r2.max():.2f}, with an average of {subset.r2.mean():.2f}. "
                f"The original test gave {forest.r2:.2f}, so it was a little more favourable than average.",
                "All five parts come from the same file. Only records from elsewhere can show how the model works on new people.",
                [("Method", "Five unshuffled folds of the full dataset, with the model refitted in each."),
                 ("Result", f"Mean R² {subset.r2.mean():.4f}, standard deviation {subset.r2.std(ddof=0):.4f}. "
                  f"Mean MAE {money(subset.mae_usd.mean())}."),
                 ("Limits", "Training samples overlap, so the standard deviation is not a confidence interval.")])
    questions(
        ("Is an R² of 0.88 the same as 88% accuracy?",
         "No. It means that the model captures about 88% of the variation in the test charges. "
         f"The clearer measure for everyday use is the average miss, which is {money(forest.mae_usd)}."),
        ("What is a Random Forest?",
         "It is a group of decision trees. Each tree asks simple questions, such as whether the person smokes, and gives an "
         "estimate. The forest averages the answers of 400 trees, which is steadier than trusting one."),
        ("Why keep the Random Forest if Gradient Boosting scored slightly better?",
         "The Random Forest is the original project model, and the difference in average miss is only "
         f"{money(forest.mae_usd-boost.mae_usd)}. Gradient Boosting did better on large errors and in the five-part check, "
         "so it deserves a test on new data before any choice between them."),
        ("Could this model be used to set prices or make decisions about people?",
         "No. It has not been tested on new data, it sometimes misses by more than $10,000, and it does not know a person's "
         "medical history or level of cover. It is a demonstration of method."))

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
    insight("Choose a fictional person and press Estimate charge. The model looks for patterns learned from past records and "
            "returns one figure in US dollars.",
            f"In testing, the model missed by {money(row.mae_usd)} on average. "
            f"Half of its estimates were within about {money(row.median_abs_usd)}.",
            f"One estimate can be much further out. The largest miss in testing was {money(row.max_abs_usd)}. "
            "The model does not know about medical history or level of cover.",
            [("Model", "Original Random Forest, 400 trees and six inputs. It is loaded unchanged after a fingerprint check."),
             ("Uncertainty", "This is a point estimate. No prediction interval has been calculated or validated."),
             ("Range of inputs", "The sliders stay within the ages and BMI values in the data. Unusual combinations may still have few similar records."),
             ("Changing one input", "The difference between two profiles is a difference between model outputs. It is not a causal effect.")])
    questions(
        ("How much should I trust this figure?",
         f"Use it as a rough guide. In testing, half of the misses were below about {money(row.median_abs_usd)} and the average "
         f"miss was {money(row.mae_usd)}. {int(row.abs_over_10000)} of {int(row.n)} estimates were more than $10,000 out."),
        ("If I change smoker to non-smoker, is the difference what someone would save?",
         "No. It compares two different fictional people. It does not follow one person who stops smoking."),
        ("Why does changing sex or region make little difference?",
         "The model found little useful information in them. In testing, mixing up either one changed the average miss only slightly."))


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
