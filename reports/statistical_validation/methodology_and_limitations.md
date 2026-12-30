# How the statistics were checked

**Healthcare Insurance · Phase 2 · Reference commit `0076e41`**

This document accompanies the [validation report](statistical_validation_report.md). The calculation appendix reconstructs both CSV files in memory and checks them against the delivered values. It never executes notebook cells, imports project scripts, loads a serialised model or writes to the project.

## 1. Source and population

The [README](../../README.md) cites a [Kaggle listing](https://www.kaggle.com/datasets/willianoliveiragibin/healthcare-insurance). This review uses the two repository snapshots below. It does not establish their original sampling design, collection period, independence, representativeness or status as genuine policyholder records. Currency follows the project's USD convention. The files do not establish an annual measurement window, a premium, or what an individual paid out of pocket.

| Input | SHA-256 after normalising CRLF to LF |
|---|---|
| [Raw CSV](../../data/v1/raw/insurance.csv) | `6e3894cf7d9210613f62c866684055decea694345cd4f244ecd7167041578c68` |
| [Processed CSV](../../data/v1/processed/insurance_clean.csv) | `0b684f9f627695c9bb3b5ce8d649df666794e0c8665d541bbee116b2d6d868de` |

Start with 1,338 raw records. Keep the first occurrence of each complete seven-field row in original order, as in [v1 ETL](../../src/v1/etl.py). One repeated row drops out. There are no missing cells, and the text fields are already standardised. Recreate the three derived fields with the historical right-closed bins. All 1,337 rows and ten fields match the processed CSV exactly after parsing. Comparing against left-closed BMI bins is a quality check only. Neither the data nor the original category assignments were changed.

Without unique identifiers, identical rows could describe different people, and different rows could describe the same person. The analysis assumes independent observations. No sampling weights, dates, clusters, policy terms or longitudinal outcomes are available. Statistical uncertainty is conditional on the stated assumptions. It cannot measure selection bias.

## 2. Reproduction and additional checks

| Question | Historical calculation | Additional Phase 2 checks |
|---|---|---|
| Distribution | Counts, frequencies, mean, sample SD, min, quartiles, max | Raw versus processed reconciliation, IQR, sample variance, skewness, excess kurtosis, upper fence and subgroup summaries |
| Smoking and charges | Two-sided Welch test | Manual standard error and degrees of freedom, SciPy cross-check, 95% interval, mean ratio, median gap, Hedges’ g and variance test |
| Correlation | Pearson correlations for four numeric variables | Fisher intervals, Holm adjustment across the six pairs, Spearman sensitivity, within-group and point-biserial associations |
| Region | One-way equal-variance ANOVA | Sums-of-squares cross-check, median-centred Levene test, Welch ANOVA, effect sizes, six pairwise Welch tests with Holm correction |
| Regression | Additive OLS with conventional standard errors | Independent least-squares check, residual diagnostics, influence, VIF, HC3, joint region tests and a smoking-by-BMI interaction |
| Prediction summaries | Original holdout, impurity importances and five fold scores | Direct error calculations and descriptive checks of statements about the residuals. No model selection or optimisation |

### Descriptive measures and inference

- Use sample SD and variance with divisor *n* − 1. Quartiles use linear interpolation. The upper screening fence is Q3 + 1.5 × IQR. Retain all observations above it. The descriptive skew and excess kurtosis use pandas sample corrections. The Jarque–Bera diagnostics use moment skew and ordinary kurtosis, so the definitions differ.
- Use two-sided alternatives for mean differences, correlations and slope tests. F and diagnostic tests use their upper tails. The historical threshold is 0.05. Report the observed direction separately. No retrospective one-sided conversion was made.
- The smoking contrast is **yes minus no**. Welch uses SE = √(s₁²/n₁ + s₀²/n₀) and Welch–Satterthwaite degrees of freedom. The interval is the observed gap ± the 97.5th percentile of that t distribution times SE. With large groups, inference about the means is more plausible despite skew. It still requires independent records and finite variance. It is sensitive to extreme charges.
- The primary effect size is the difference in USD. Hedges’ g divides the gap by the pooled within-group SD and applies the exact gamma-function bias correction. The pooled scale depends on the group mix when variances differ. It is a descriptive supplement. The Welch test does not pool the variances.
- Pearson measures linear association. Its usual p-values rely on a bivariate normal reference and Fisher intervals are approximate. Skew, binary or discrete variables and mixtures make those assumptions imperfect. Spearman uses ranks and approximate two-sided p-values. Smoking is coded yes = 1 for the point-biserial correlation. The direct Welch comparison addresses unequal variances.
- Classical ANOVA compares between-group and within-group mean squares. Eta squared is the between-group share of total variation. Omega squared adjusts for residual variation and degrees of freedom. Welch ANOVA relaxes equal variances. All four groups are large, but right-skew and unequal variances warrant sensitivity checks. Pairwise intervals are pointwise. Use the Holm-adjusted p-values for the six comparisons.
- The three historical questions retain their original nominal results. They were not documented as a preregistered family. There is no claim of overall 5% error control across the project. The six Pearson tests and six pairwise regional tests have separate Holm adjustments. Additional model specifications and diagnostics are exploratory. A 95% confidence procedure targets 95% coverage under repeated sampling and its assumptions. No interval here guarantees an individual outcome.

### Model specification and diagnostics

The original model regresses charges on an intercept, age, continuous BMI, children, smoking, sex and three region indicators. Reference levels are non-smoker, female and northeast. Coefficients compare fitted conditional means while holding the other included predictors fixed. The intercept describes zero age and BMI, outside the observed range. A linear slope is a model summary and can hide curvature.

HC3 adjusts the covariance matrix using leverage-adjusted squared residuals. The estimates stay fixed in the additive model. Intervals use residual degrees of freedom and a t reference. HC3 cannot correct omitted variables, dependence or an inadequate mean specification. The studentised Breusch–Pagan test (Koenker version) examines residual variance against the design matrix. Jarque–Bera and the omnibus normality test assess residual shape. Durbin–Watson is reproduced for completeness. CSV row order has no known temporal interpretation.

VIF is calculated for each non-intercept design column against the remaining columns including the intercept. Cook’s distance above 4/n flags observations for review. No observation was discarded for influence. The interaction model centres BMI at 30 and adds (BMI − 30) × smoker. The non-smoker slope is the centred BMI coefficient. The smoker slope is its sum with the interaction coefficient. Their intervals use the full HC3 covariance matrix. The smoking coefficient now compares groups at BMI 30. This centring value imposes no threshold. The joint region F tests assess all three indicators together conditional on each model.

The prediction replay uses the same six inputs, training-only encoding, 80/20 split, seed 42 and 400-tree forest as notebook cell 61. One worker limits numerical scheduling variation. Five unshuffled regression folds use all 1,337 rows as in cell 71, separately from the holdout analysis. Their training sets overlap. Fold SD uses divisor five. Errors are actual minus predicted. The model replay concerns the published procedure only. The committed binary and the hosted app were not evaluated.

## 3. Reading the evidence files

- [verified_statistics.csv](verified_statistics.csv) contains one value per section, group, variable and metric. For frequencies and proportions, **n** is the denominator. For subgroup summaries it is the number in the group. The 50% metric is the median. Category counts give the mode and its frequency. Shares and MAPE are fractions, except `pct_higher` in percent. Amounts are in USD, variance in squared units, age in years and BMI in kg/m².
- [statistical_test_results.csv](statistical_test_results.csv) contains one comparison, diagnostic or coefficient per row. **n** is the analysis sample including both groups or the full model for a contrast. **df1** is the sole degrees of freedom for t and chi-square tests or the numerator for F. **df2** is the F denominator. **p_holm** appears only for the two specified families. Underflow in extreme tails is recorded as a bound in **p_less_than**, never as an exact zero. Other empty fields are inapplicable or outside the reported method.
- Reproduction rows include the charge Welch test, six full-sample Pearson estimates, classical ANOVA, additive OLS and forest summaries. Diagnostic, robust, interaction, rank and multiplicity results are validation additions. Displayed figures in the report are rounded only after calculation.

## 4. Reproduce the checks

The run used Python 3.12.8, NumPy 1.26.1, pandas 2.1.1, SciPy 1.13.1, statsmodels 0.14.6 and scikit-learn 1.3.1. The local SciPy, statsmodels and joblib versions differ from the repository pins. Joblib 1.5.3 was installed. This check did not install packages or change those pins.

From the repository root, run the Python block below in that environment, or save the block as a temporary Python file outside the repository and run it from the root. Compare the printed hashes with the table above. A successful run checks all numeric rows against the supplied CSVs. The tolerance for p-values is relative only, so small probabilities cannot pass merely because both are close to zero.

<details>
<summary>Independent calculation and verification code</summary>

```python
from pathlib import Path
from itertools import combinations
import hashlib
import numpy as np
import pandas as pd
from scipy import stats as st
from scipy.special import gammaln
import statsmodels.api as sm
from statsmodels.stats.oneway import anova_oneway
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.stattools import jarque_bera, durbin_watson
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split, cross_val_score

base = Path("data/v1")
raw_path = base / "raw/insurance.csv"
clean_path = base / "processed/insurance_clean.csv"
for path in (raw_path, clean_path):
    print(path, hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest())
raw = pd.read_csv(raw_path)
saved = pd.read_csv(clean_path)
d = raw.drop_duplicates().reset_index(drop=True)
assert raw.shape == (1338, 7) and d.shape == (1337, 7)
assert not raw.isna().any().any() and not saved.isna().any().any()
assert all(raw[c].eq(raw[c].str.strip().str.lower()).all() for c in ("smoker","sex","region"))
pd.testing.assert_frame_equal(d, saved[d.columns], check_exact=True)
d["age_group"] = pd.cut(d.age, [17,25,35,45,55,65,100],
    labels=["18-25","26-35","36-45","46-55","56-65","66+"]).astype(str)
bins = [0,18.5,25,30,100]
labels = ["underweight","normal","overweight","obese"]
d["bmi_category"] = pd.cut(d.bmi, bins, labels=labels).astype(str)
d["is_parent"] = (d.children > 0).astype("int64")
pd.testing.assert_frame_equal(d, saved, check_exact=True)
intended = pd.cut(d.bmi, bins, labels=labels, right=False).astype(str)
n = len(d)
S, T = [], []
def record(section, group, variable, size, **items):
    for metric, value in items.items():
        S.append(dict(section=section, group=group, variable=variable,
                      n=size, metric=metric, value=value))
def test(section, method, term, count, kind, stat, p, df1=None, df2=None,
         estimate=None, se=None, ci=(None,None), adjusted=None):
    T.append(dict(section=section, method=method, term=term, n=count,
        estimate=estimate, std_error=se, ci95_low=ci[0], ci95_high=ci[1],
        statistic_type=kind, statistic=stat, df1=df1, df2=df2,
        p_value=p, p_holm=adjusted))
def describe(section, group, x):
    q1, med, q3 = x.quantile([.25,.5,.75])
    values = dict(x.describe())
    values.update(variance=x.var(), iqr=q3-q1, skew=x.skew(),
                  excess_kurtosis=x.kurt(), missing=x.isna().sum())
    record(section, group, x.name, len(x), **values)
for name, frame in (("raw", raw), ("v1", d)):
    record(name, "all", "rows", len(frame), duplicates=frame.duplicated().sum(),
           missing_cells=frame.isna().sum().sum(), columns=frame.shape[1])
    for col, x in frame.items():
        if pd.api.types.is_numeric_dtype(x):
            describe(name, "all", x)
        if x.dtype == object or col in ["children","is_parent"]:
            record(name,"all",col,len(x),unique=x.nunique())
            if x.dtype == object:
                record(name,"all",col,len(x),missing=x.isna().sum())
            for level, count in x.value_counts().items():
                record(name,str(level),col,len(x),frequency=count, proportion=count/len(x))
for b in bins[1:-1]:
    hit = d.bmi == b
    record("boundary", str(b), "bmi", hit.sum(), inconsistent=(hit & (intended != d.bmi_category)).sum())
for col in ["smoker","region","sex","age_group","bmi_category","children","is_parent"]:
    for key, part in d.groupby(col):
        describe("charges_by_"+col, str(key), part.charges)
        if col == "smoker":
            describe("bmi_by_smoker", key, part.bmi)
        if col == "region":
            record("region",key,"smoker",len(part), proportion_yes=part.smoker.eq("yes").mean())
y = d.charges
yes = d.smoker.eq("yes")
iqr = y.quantile(.75)-y.quantile(.25)
upper = y.quantile(.75)+1.5*iqr
record("distribution","all","charges",n, upper_fence=upper, above_fence=(y>upper).sum(),
       between_1000_20000=y.between(1000,20000).sum(), above_60000=(y>60000).sum(),
       smokers_above_20000=(yes & (y>20000)).sum(), above_20000=(y>20000).sum())

def welch(a,b):
    delta = a.mean()-b.mean()
    va,vb = a.var()/len(a), b.var()/len(b)
    se = np.sqrt(va+vb)
    df = (va+vb)**2/(va**2/(len(a)-1)+vb**2/(len(b)-1))
    t = delta/se
    p = 2*st.t.sf(abs(t), df)
    ci = delta+np.array([-1,1])*st.t.ppf(.975,df)*se
    check = st.ttest_ind(a,b,equal_var=False)
    np.testing.assert_allclose([t,p,df,*ci],
        [check.statistic,check.pvalue,check.df,*check.confidence_interval()],rtol=1e-10,atol=0)
    return t,p,df,delta,se,ci
for col in ["charges","bmi"]:
    a,b = d.loc[yes,col],d.loc[~yes,col]
    t,p,df,delta,se,ci = welch(a,b)
    test("smoking","Welch",col+" yes - no",n,"t",t,p,df,estimate=delta,se=se,ci=ci)
    pooled = np.sqrt(((len(a)-1)*a.var()+(len(b)-1)*b.var())/(n-2))
    nu = n-2
    J = np.exp(gammaln(nu/2)-.5*np.log(nu/2)-gammaln((nu-1)/2))
    record("smoking","yes vs no",col,n,hedges_g=J*delta/pooled,
        mean_ratio=a.mean()/b.mean(), pct_higher=100*delta/b.mean(),
        median_gap=a.median()-b.median(), variance_ratio=a.var()/b.var())
    lev = st.levene(a,b,center="median")
    test("smoking","Brown-Forsythe variance",col,n,"F",*lev,1,n-2)

def correlations(group, a, b):
    r,p = st.pearsonr(a,b)
    df = len(a)-2
    t = r*np.sqrt(df/(1-r*r))
    ci = np.tanh(np.arctanh(r)+np.array([-1,1])*st.norm.ppf(.975)/np.sqrt(len(a)-3))
    term = a.name+" vs "+b.name
    test(group,"Pearson",term,len(a),"t",t,p,df,estimate=r,ci=ci)
    rho,ps = st.spearmanr(a,b)
    test(group,"Spearman",term,len(a),"rho",rho,ps,estimate=rho)
for x,z in combinations(["age","bmi","children","charges"],2):
    correlations("all pairs",d[x],d[z])
pearson = [row for row in T if row["method"]=="Pearson"]
for row, p in zip(pearson,multipletests([row["p_value"] for row in pearson], method="holm")[1]):
    row["p_holm"] = p
for key, part in d.groupby("smoker"):
    correlations("smoker="+key,part.bmi,part.charges)
correlations("point biserial",yes.astype(int),d.bmi)

regions = {key:part.charges for key,part in d.groupby("region")}
groups = list(regions.values())
k = len(groups)
ssb = sum(len(g)*(g.mean()-y.mean())**2 for g in groups)
sst = ((y-y.mean())**2).sum()
msw = (sst-ssb)/(n-k)
f = ssb/(k-1)/msw
np.testing.assert_allclose(f, st.f_oneway(*groups).statistic)
test("region","Classical ANOVA","charges",n,"F",f,st.f.sf(f,k-1,n-k),k-1,n-k)
record("region","all","charges",n,eta_squared=ssb/sst,omega_squared=(ssb-(k-1)*msw)/(sst+msw),
       range_of_means=max(g.mean() for g in groups)-min(g.mean() for g in groups))
test("region","Brown-Forsythe variance","charges",n,"F",*st.levene(*groups,center="median"),k-1,n-k)
wa = anova_oneway(groups,use_var="unequal")
test("region","Welch ANOVA","charges",n,"F",wa.statistic,wa.pvalue,*wa.df)
pairs = [(i,j,welch(regions[i],regions[j])) for i,j in combinations(regions,2)]
for (i,j,(t,p,df,delta,se,ci)),adj in zip(pairs,multipletests([a[2][1] for a in pairs],method="holm")[1]):
    test("region pairs","Welch",i+" - "+j,len(regions[i])+len(regions[j]),"t",t,p,df,
         estimate=delta,se=se,ci=ci,adjusted=adj)

# Check whether unreconciled figures are reproduced before deduplication.
for key, part in raw.groupby("smoker"):
    describe("raw_charges_by_smoker",key,part.charges)
for col in ["age","bmi","children"]:
    record("raw","all",col,len(raw),pearson_with_charges=raw[col].corr(raw.charges))
record("raw","yes vs no","charges",len(raw),
       mean_gap=raw.loc[raw.smoker=="yes","charges"].mean()-raw.loc[raw.smoker=="no","charges"].mean())

X = pd.DataFrame(dict(const=1., age=d.age, bmi=d.bmi, children=d.children,
    smoker_yes=yes, sex_male=d.sex.eq("male"), region_northwest=d.region.eq("northwest"),
    region_southeast=d.region.eq("southeast"), region_southwest=d.region.eq("southwest"))).astype(float)
assert np.linalg.matrix_rank(X) == X.shape[1]
fit = sm.OLS(y,X).fit()
np.testing.assert_allclose(fit.params, np.linalg.lstsq(X,y,rcond=None)[0],rtol=1e-10)
def coefficients(section, model):
    for i,term in enumerate(model.model.exog_names):
        test(section,"OLS",term,n,"t",np.asarray(model.tvalues)[i],
            np.asarray(model.pvalues)[i],model.df_resid,estimate=np.asarray(model.params)[i],
            se=np.asarray(model.bse)[i],ci=np.asarray(model.conf_int())[i])
def diagnostics(section, model):
    resid = model.resid
    describe(section,"all",resid.rename("residual"))
    jb,p,skew,kurt = jarque_bera(resid)
    test(section,"Jarque-Bera","residuals",n,"chi2",jb,p,2)
    test(section,"D'Agostino-Pearson","residuals",n,"chi2",*st.normaltest(resid),2)
    lm,p,ff,pf = het_breuschpagan(resid,model.model.exog,robust=True)
    test(section,"Koenker-Breusch-Pagan","variance",n,"LM",lm,p,model.df_model)
    test(section,"BP auxiliary F","variance",n,"F",ff,pf,model.df_model,model.df_resid)
    test(section,"OLS overall","all slopes",n,"F",model.fvalue,model.f_pvalue,
         model.df_model,model.df_resid)
    cooks = model.get_influence().cooks_distance[0]
    record(section,"all","model",n,r2=model.rsquared,adjusted_r2=model.rsquared_adj,
           AIC=model.aic,BIC=model.bic,log_likelihood=model.llf,
           residual_sd=np.sqrt(model.mse_resid),condition_number=model.condition_number,
           durbin_watson=durbin_watson(resid),residual_skew=skew,residual_kurtosis=kurt,
           max_cooks_d=cooks.max(),cooks_above_4_over_n=(cooks>4/n).sum(),
           negative_fits=(model.fittedvalues<0).sum())
    for flag,key in [(yes,"yes"),(~yes,"no")]:
        record(section,key,"residual",flag.sum(),sd=resid[flag].std(),mean=resid[flag].mean())
diagnostics("additive",fit)
coefficients("additive",fit)
hc = fit.get_robustcov_results(cov_type="HC3",use_t=True)
coefficients("additive HC3",hc)
for j,term in enumerate(X.columns[1:],1):
    record("additive","all",term,n,vif=variance_inflation_factor(X.values,j))
Z = X.copy()
Z["bmi"] -= 30
Z = Z.rename(columns={"bmi":"bmi_minus_30"})
Z["bmi_x_smoker"] = Z.bmi_minus_30 * Z.smoker_yes
interaction = sm.OLS(y,Z).fit()
diagnostics("interaction",interaction)
ih = interaction.get_robustcov_results(cov_type="HC3",use_t=True)
coefficients("interaction HC3",ih)
for key in ["no","yes"]:
    contrast = np.zeros(Z.shape[1])
    contrast[Z.columns.get_loc("bmi_minus_30")] = 1
    contrast[-1] = int(key=="yes")
    s = ih.t_test(contrast)
    test("interaction HC3","BMI slope","smoker="+key,n,"t",s.tvalue.item(),s.pvalue.item(),
         ih.df_resid,estimate=s.effect.item(),se=s.sd.item(),ci=s.conf_int()[0])
for model,key in [(hc,"additive HC3"),(ih,"interaction HC3")]:
    restriction = np.eye(len(model.params))[[6,7,8]]
    ftest = model.f_test(restriction)
    test(key,"joint region","region indicators",n,"F",float(ftest.fvalue),
         float(ftest.pvalue),ftest.df_num,ftest.df_denom)

# In-memory replay of the original notebook only. Never load or save a model.
features = ["age","sex","bmi","children","smoker","region"]
cat = ["sex","smoker","region"]
num = ["age","bmi","children"]
xt,xv,yt,yv = train_test_split(d[features],y,test_size=.2,random_state=42)
prep = ColumnTransformer([("cat",OneHotEncoder(handle_unknown="ignore"),cat),
                          ("num","passthrough",num)])
pipe = make_pipeline(prep,RandomForestRegressor(n_estimators=400,random_state=42,n_jobs=1))
pipe.fit(xt,yt)
pred = pipe.predict(xv)
err = yv-pred
record("forest","test","charges",len(yv),mae=err.abs().mean(),rmse=np.sqrt((err**2).mean()),
       r2=1-err.dot(err)/((yv-yv.mean())**2).sum(),max_abs=err.abs().max(),
       mae_over_overall_mean=err.abs().mean()/y.mean(),mape=(err.abs()/yv).mean())
describe("forest","test",err.rename("residual"))
for key, part in xv.groupby("smoker"):
    e = err.loc[part.index]
    record("forest","smoker="+key,"residual",len(e),sd=e.std(),mean=e.mean(),mae=e.abs().mean())
for key, part in err.groupby(pd.qcut(pred,4,labels=False)):
    record("forest","prediction quartile "+str(key+1),"residual",len(part),
           sd=part.std(),mean=part.mean(),mae=part.abs().mean())
for col,value in zip(pipe[0].get_feature_names_out(),pipe[1].feature_importances_):
    record("forest","training",col,len(xt),impurity_importance=value)
scores = cross_val_score(pipe,d[features],y,cv=5,scoring="r2",n_jobs=1)
for i,(score,holdout) in enumerate(zip(scores,np.array_split(np.arange(n),5)),1):
    record("forest","fold "+str(i),"charges",len(holdout),r2=score)
record("forest","5-fold","charges",n,mean_r2=scores.mean(),sd_r2=scores.std())
record("forest","training","smoker",len(xt),combined_importance=pipe[1].feature_importances_[2:4].sum())
record("forest","training","region",len(xt),combined_importance=pipe[1].feature_importances_[4:8].sum())
for col in ["age","bmi","children","charges"]:
    np.testing.assert_allclose(d[col].mean(),sum(d[col])/n)
for i,j in combinations(num+["charges"],2):
    np.testing.assert_allclose(d[i].corr(d[j]),st.pearsonr(d[i],d[j]).statistic)
stats_table = pd.DataFrame(S)
test_table = pd.DataFrame(T)
assert not stats_table.duplicated(["section","group","variable","metric"]).any()
assert not test_table.duplicated(["section","method","term"]).any()
assert test_table.p_value.between(0,1).all() and np.isfinite(stats_table.value).all()
assert (test_table.dropna(subset=["ci95_low"]).eval("ci95_low <= estimate <= ci95_high")).all()

# Preserve underflow as an upper bound, never as p = 0.
tiny = test_table.p_value.eq(0)
test_table["p_less_than"] = np.where(tiny,1e-300,np.nan)
test_table.loc[tiny,"p_value"] = np.nan
tables = {"verified_statistics.csv":stats_table,"statistical_test_results.csv":test_table}

out = Path("reports/statistical_validation")
for name, table in tables.items():
    reference = pd.read_csv(out/name, float_precision="round_trip")
    pd.testing.assert_frame_equal(table, reference, check_dtype=False,
                                  check_exact=False, rtol=1e-8, atol=1e-8)
    for field in ["p_value","p_holm","p_less_than"]:
        if field in table:
            np.testing.assert_allclose(table[field],reference[field],
                                       rtol=1e-8,atol=0,equal_nan=True)
    print(name,len(table),"rows verified")
```

</details>
