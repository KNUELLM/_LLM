# ==============================================================================
# Evaluation Metrics for Human-Machine Agreement Analysis
#
# Description:
#     1. Accuracy
#     2. Macro-F1
#     3. Weighted-F1
#     4. Unweighted Cohen's kappa
#     5. Linear-weighted Cohen's kappa
#     6. Quadratic-weighted Cohen's kappa (QWK)
#     7. Ordinal Krippendorff's alpha
#     8. Gwet's AC1
#     9. Gwet's AC2 (ordinal weights)
#    10. Binned Jensen-Shannon divergence (JSD_b; based on independent raters)
#
# Expected Input Data Columns:
#   - rater_1   : First independent human rating (integer 1-5)
#   - rater_2   : Second independent human rating (integer 1-5)
#   - consensus : Adjudicated human consensus rating (integer 1-5)
#   - c1..c5    : Model predictions across prompting conditions (integer 1-5)
# ==============================================================================

if (!require("pacman")) install.packages("pacman")
pacman::p_load(dplyr, data.table, purrr, psych, irr, irrCAC, MLmetrics)

# ==============================================================================
# Core Evaluation Metrics (10 Metrics)
# ==============================================================================

#' Square-root Jensen-Shannon divergence between two discrete probability vectors
calc_jsd <- function(p, q) {
  m <- 0.5 * (p + q)
  kl_div <- function(x, y) ifelse(x > 0 & y > 0, x * log(x / y), 0)
  sqrt(0.5 * sum(kl_div(p, m)) + 0.5 * sum(kl_div(q, m)))
}

#' Support-weighted F1 score across a fixed 5-point ordinal scale (1-5)
weighted_f1_multi <- function(true, pred, levels_scale = 1:5) {
  tbl <- table(factor(true, levels = levels_scale))
  f1_per_class <- sapply(names(tbl), function(cl) {
    f <- F1_Score(
      y_pred = as.integer(pred == cl),
      y_true = as.integer(true == cl),
      positive = 1
    )
    ifelse(is.na(f), 0, f)
  })
  sum(f1_per_class * as.numeric(tbl)) / sum(tbl)
}

#' Unweighted macro-averaged F1 score across all 5 ordinal categories (1-5)
macro_f1_multi <- function(true, pred, levels_scale = 1:5) {
  f1_per_class <- sapply(levels_scale, function(cl) {
    f <- F1_Score(
      y_pred = as.integer(pred == cl),
      y_true = as.integer(true == cl),
      positive = 1
    )
    ifelse(is.na(f), 0, f)
  })
  mean(f1_per_class)
}

#' Binned Jensen-Shannon divergence (JSD_b) based on independent human ratings
#'
#' Assigns each utterance to a bin defined by the midpoint (median) of the two
#' independent human ratings (rater_1, rater_2), pools those two ratings within
#' each bin, and computes the sample-weighted average JSD across bins.
calculate_binned_jsd <- function(data, pred_col, human_cols = c("rater_1", "rater_2"),
                                 levels_scale = 1:5) {
  df_proc <- as.data.frame(data)
  df_proc$bin_id <- apply(df_proc[, human_cols, drop = FALSE], 1, median, na.rm = TRUE)

  bin_summary <- df_proc %>%
    group_by(bin_id) %>%
    summarise(
      n_samples  = n(),
      human_dist = list(unlist(across(all_of(human_cols)))),
      llm_dist   = list(!!sym(pred_col)),
      .groups    = "drop"
    ) %>%
    mutate(
      bin_weight = n_samples / sum(n_samples),
      jsd = map2_dbl(human_dist, llm_dist, function(h, m) {
        h_prob <- table(factor(h, levels = levels_scale)) %>% prop.table() %>% as.numeric()
        m_prob <- table(factor(m, levels = levels_scale)) %>% prop.table() %>% as.numeric()
        calc_jsd(h_prob, m_prob)
      })
    )

  sum(bin_summary$jsd * bin_summary$bin_weight, na.rm = TRUE)
}

#' Compute all 10 evaluation metrics for a single prompting condition
evaluate_condition <- function(data, pred_col, levels_scale = 1:5) {
  a <- factor(data$consensus, levels = levels_scale)
  b <- factor(data[[pred_col]], levels = levels_scale)
  if (length(na.omit(a)) == 0) return(NULL)

  a_num <- as.numeric(a)
  b_num <- as.numeric(b)

  acc         <- mean(as.integer(a == b), na.rm = TRUE)
  m_f1        <- macro_f1_multi(a, b, levels_scale)
  w_f1        <- weighted_f1_multi(a, b, levels_scale)
  k_alpha_ord <- tryCatch(
    kripp.alpha(t(cbind(a_num, b_num)), method = "ordinal")$value,
    error = function(e) NA_real_
  )
  ac1 <- gwet.ac1.raw(cbind(a_num, b_num), weight = "unweighted", categ.labels = levels_scale)$est$coeff.val
  ac2 <- gwet.ac1.raw(cbind(a_num, b_num), weight = "ordinal",    categ.labels = levels_scale)$est$coeff.val

  if (length(unique(b_num)) == 1 || length(unique(a_num)) == 1) {
    k_uw <- 0; k_lin <- 0; k_qwk <- 0
  } else {
    k_uw  <- cohen.kappa(x = cbind(a_num, b_num), levels = levels_scale)$kappa
    k_lin <- cohen.kappa(x = cbind(a_num, b_num), w.exp = 1, levels = levels_scale)$weighted.kappa
    k_qwk <- cohen.kappa(x = cbind(a_num, b_num), w.exp = 2, levels = levels_scale)$weighted.kappa
  }

  jsd_b <- calculate_binned_jsd(data, pred_col, c("rater_1", "rater_2"), levels_scale)

  data.frame(
    Condition      = pred_col,
    Accuracy       = acc,
    Macro_F1       = m_f1,
    Weighted_F1    = w_f1,
    Kappa          = k_uw,
    Weighted_Kappa = k_lin,
    QWK            = k_qwk,
    K_Alpha_Ord    = k_alpha_ord,
    AC1            = ac1,
    AC2            = ac2,
    Binned_JSD     = jsd_b,
    stringsAsFactors = FALSE
  )
}

#' Compute all 10 metrics across prompting conditions
evaluate_all_conditions <- function(data, machine_cols = c("c1", "c2", "c3", "c4", "c5")) {
  if (nrow(data) == 0) return(NULL)
  bind_rows(lapply(machine_cols, function(col) evaluate_condition(data, col)))
}
