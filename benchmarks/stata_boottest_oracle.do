* Reproducible StataNow 19.5 SE + Roodman boottest 4.5.5 oracle & timing script
* Usage (batch mode):
*   /Applications/StataNow/StataSE.app/Contents/MacOS/stata-se -b do benchmarks/stata_boottest_oracle.do
*
* Produces:
*   1. Exact 17-digit WCR & WCU p-values on Stata sysuse nlsw88 (G = 12, 2^12 = 4,096 exact)
*   2. Multi-seed (3 independent MT19937 seeds) PortWatch 80k B = 99,999 WCR p-values
*   3. Warm-session compute-only timer for boottest after Mata initialization (5 trials after 1 warmup)

clear all
set more off
version 19.5

display "=== 1. NLSW88 EXACT 2^12 = 4,096 ENUMERATION ORACLE ==="
sysuse nlsw88, clear
keep wage tenure ttl_exp union collgrad industry
drop if missing(wage, tenure, ttl_exp, union, collgrad, industry)

regress wage tenure ttl_exp union collgrad, vce(cluster industry)
display "NLSW88_N=" e(N) " G=" e(N_clust)
display "UNION_BETA=" %21.17g _b[union]
display "UNION_SE=" %21.17g _se[union]
display "UNION_T=" %21.17g (_b[union]/_se[union])
display "TENURE_BETA=" %21.17g _b[tenure]
display "TENURE_SE=" %21.17g _se[tenure]
display "TENURE_T=" %21.17g (_b[tenure]/_se[tenure])

boottest union, reps(9999) nograph noci
display "UNION_P_WCR=" %21.17g r(p) " DRAWS=" r(B)
boottest union, reps(9999) nonull nograph noci
display "UNION_P_WCU=" %21.17g r(p) " DRAWS=" r(B)

boottest tenure, reps(9999) nograph noci
display "TENURE_P_WCR=" %21.17g r(p) " DRAWS=" r(B)
boottest tenure, reps(9999) nonull nograph noci
display "TENURE_P_WCU=" %21.17g r(p) " DRAWS=" r(B)

display "=== 2. PORTWATCH 80K MULTI-SEED B=99,999 ORACLE & WARM-SESSION TIMING ==="
* Expects portwatch_80k_wb.dta (exported from data/portwatch_80k.bin with columns y, x0..x4, port)
capture confirm file "/tmp/portwatch_80k_wb.dta"
if _rc == 0 {
    use "/tmp/portwatch_80k_wb.dta", clear
    regress y x0 x1 x2 x3 x4, vce(cluster port)
    display "PW_N=" e(N) " G=" e(N_clust)
    display "PW_BETA=" %21.17g _b[x3]
    display "PW_SE=" %21.17g _se[x3]
    display "PW_T=" %21.17g (_b[x3]/_se[x3])

    * Multi-seed B=99,999 WCR check (3 independent MT19937 seeds)
    foreach sd in 12345 23456 34567 {
        boottest x3, reps(99999) seed(`sd') nograph noci
        display "PW_B99999_SEED_`sd'_P=" %21.17g r(p)
    }

    * Warm-session timing (Mata already initialized above): 5 trials of B=99,999
    forvalues t = 1/5 {
        timer clear 1
        timer on 1
        quietly boottest x3, reps(99999) seed(12345) nograph noci
        timer off 1
        quietly timer list 1
        display "PW_WARM_B99999_TRIAL_`t'_MS=" %12.4f (r(t1) * 1000)
    }

    * Warm-session timing: 5 trials of B=9,999
    forvalues t = 1/5 {
        timer clear 2
        timer on 2
        quietly boottest x3, reps(9999) seed(12345) nograph noci
        timer off 2
        quietly timer list 2
        display "PW_WARM_B9999_TRIAL_`t'_MS=" %12.4f (r(t2) * 1000)
    }
}
else {
    display "NOTE: /tmp/portwatch_80k_wb.dta not present; skipped PortWatch section."
}
