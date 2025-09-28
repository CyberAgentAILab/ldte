rm(list = ls())

##==============================================================================
## library and source files   
##==============================================================================
library(dplyr)
library(ggplot2)
library(foreign)
library(xgboost) # gradient boosting for model training
library(fastglm)
library(randomForest)
# library(grf)
library(doMC) # parallel computing for cv.glmnet
library(glmnet)
library(ggpubr) # arrange multiple plots
library(doParallel)
library(haven) # import Stata file
library(RColorBrewer)
library(reshape2)
library(xtable)
# Source file
source( "functions_LDTE.R")
# Colors
cb_colors = brewer.pal(n = 8, name = "Dark2") # discrete colorblind palette

# Register cores for parallelization
num_cores = detectCores()
registerDoMC(cores = num_cores)
registerDoParallel(cores = num_cores) # Parallel backend

##==============================================================================
## load data
##==============================================================================
df.full = read.csv("./data_oregon_listetal_full.csv") # Y is outcome, W is random assignment, D is actual enrollment
summary(df.full)

df = df.full %>% 
  filter(numhh_list!=3) %>%
  na.omit() %>%
  mutate(S=numhh_list, Z=W) %>% # rename strata variable as S and IV variable as Z
  data.frame() 
summary(df)

# extract covariate names 
covariate_names = colnames(df[,6:33])

##------------------------------------------------------------------------------
## Estimation setup
##------------------------------------------------------------------------------
# Locations for DTE
vec.loc = seq(0, 15, by = 1) 
# Location for PTE
vec.loc.up = vec.loc
vec.loc.low = c(0-1, vec.loc[-length(vec.loc)])

# Number of folds for cross-fitting
F = 2
# Number of bootstrap replications
boot.size = 500

##------------------------------------------------------------------------------
## Regression-adjusted DTE and PTE
##------------------------------------------------------------------------------
# F-fold cross-fitting setup
set.seed(123)
df$folds = sample(c(1:F), nrow(df), replace=TRUE) 

### DTE
start_time = Sys.time()
res.dte = local.DTE.ML.estimation(df, vec.loc, "gradient_boosting", 1)
end_time = Sys.time()
print(paste("Time spent:", end_time-start_time))

ldte = res.dte$numerator/res.dte$denominator
ldte.ra = res.dte$numerator.ra/res.dte$denominator.ra

# Run bootstrap in parallel
start_time = Sys.time()
res.dte.boot = foreach(i=1:boot.size) %dopar%  local.DTE.bootstrap(i)
end_time = Sys.time()
print(paste("Time spent:", end_time-start_time))

saveRDS(res.dte.boot, file=paste0("./result/oregon/ldte_boot_estimates.rds"))

# Calculate standard errors
ldte_boot_matrix = sapply(res.dte.boot, function(x) x$ldte) # Stack all LDTE estimates across bootstrap
ldte.ra_boot_matrix = sapply(res.dte.boot, function(x) x$ldte.ra ) # Stack all RA LDTE estimates across bootstrap

ldte.se = apply(ldte_boot_matrix, 1, sd)
ldte.ra.se = apply(ldte.ra_boot_matrix, 1, sd)


### PTE
start_time = Sys.time()
res.pte = local.PTE.ML.estimation(df, vec.loc.up, vec.loc.low, "gradient_boosting", 1)
end_time = Sys.time()
print(paste("Time spent:", end_time-start_time))

lpte = res.pte$numerator/res.pte$denominator
lpte.ra = res.pte$numerator.ra/res.pte$denominator.ra

# Run bootstrap in parallel
start_time = Sys.time()
res.pte.boot = foreach(i=1:boot.size) %dopar%  local.PTE.bootstrap(i)
end_time = Sys.time()
print(paste("Time spent:", end_time-start_time))

saveRDS(res.pte.boot, file=paste0("./result/oregon/lpte_boot_estimates.rds"))

# Calculate standard errors
lpte_boot_matrix = sapply(res.pte.boot, function(x) x$lpte) # Stack all LPTE estimates across bootstrap
lpte.ra_boot_matrix = sapply(res.pte.boot, function(x) x$lpte.ra ) # Stack all RA LPTE estimates across bootstrap

lpte.se = apply(lpte_boot_matrix, 1, sd)
lpte.ra.se = apply(lpte.ra_boot_matrix, 1, sd)


# # Alternative way of estimating simple LDTE
# mat.d.y = 1* outer(df$Y, vec.loc, "<=")
# 
# df = df %>% group_by(S) %>%
#   mutate(prob_treatment = mean(Z)) %>%
#   ungroup()
# 
# ldte_numerator =  colMeans(df$Z*mat.d.y/df$prob_treatment - (1-df$Z)*mat.d.y/(1-df$prob_treatment))
# ldte_denominator = mean(df$Z*df$D/df$prob_treatment - (1-df$Z)*df$D/(1-df$prob_treatment))
# ldte.simple = ldte_numerator/ldte_denominator



# # Convert the matrix to a long-format data frame
# ldte_data_long = melt(ldte_boot_matrix, varnames = c("Group", "Observation"))
# ldte.ra_data_long = melt(ldte.ra_boot_matrix, varnames = c("Group", "Observation"))
# 
# 
# # Plot bootstrap estimates for LDTE
# ggplot(ldte_data_long, aes(x = value)) +
#   geom_histogram(bins = 20, fill = "skyblue", color = "black") +
#   facet_wrap(~ Group, ncol = 4, scales="free_x") +  # Adjust number of columns for layout
#   labs(x = "Value", y = "Frequency", title= "LDTE bootstrap estimates") +
#   theme_minimal()
# 
# # Plot bootstrap estimates for regression-adjusted LDTE
# ggplot(ldte.ra_data_long, aes(x = value)) +
#   geom_histogram(bins = 20, fill = "green", color = "black", alpha=0.3) +
#   facet_wrap(~ Group, ncol = 4, scales="free_x") +  # Adjust number of columns for layout
#   labs(x = "Value", y = "Frequency", title= "Regression-adjusted LDTE bootstrap estimates") +
#   theme_minimal()


# ##------------------------------------------------------------------------------
# ## Plot DTE (simple)
# ##------------------------------------------------------------------------------
ggplot() +
  geom_line( aes(vec.loc, ldte -1.96*ldte.se), color= cb_colors[4], linetype=2) +
  geom_line( aes(vec.loc, ldte +1.96*ldte.se), color= cb_colors[4], linetype=2) +
  geom_ribbon(aes(x    = vec.loc,
                  ymin = ldte -1.96*ldte.se,
                  ymax = ldte +1.96*ldte.se),
              fill = cb_colors[4], alpha = .3) +
  geom_line( aes(vec.loc, ldte), color = cb_colors[4]) +
  theme_bw() +
  #xlim(0, 200) +
  scale_x_continuous(breaks = seq(0,15,by=1), limit=c(0-0.5,15+0.5)) +
  geom_hline(yintercept=0, color="black", size=0.1, alpha = .3) +
  labs(title = "",
       x= "Number of ED visits", y="DTE") +
  theme(text=element_text(size=17))+
  theme(axis.text.x = element_text(hjust=0.5),
        axis.text = element_text(size = 10),
        axis.title = element_text(size = 16, face = "bold"),
        plot.title = element_text(size = 16, face = "bold"),
        legend.text = element_text(size = 14, face = "bold"),
        legend.title = element_text(size = 16, face = "bold"),
        strip.text = element_text(size = 14, face = "bold"))

ggsave("./result/Oregon_ED_DTE_simple.pdf", width=5, height =3)  ## save 
ggsave("./result/Oregon_ED_DTE_simple.png", width=5, height =3)  ## save 


# ##------------------------------------------------------------------------------
# ## Plot DTE (adjusted)
# ##------------------------------------------------------------------------------
ggplot() +
  geom_line( aes(vec.loc, ldte.ra -1.96*ldte.ra.se), color= cb_colors[5], linetype=2) +
  geom_line( aes(vec.loc, ldte.ra +1.96*ldte.ra.se), color= cb_colors[5], linetype=2) +
  geom_ribbon(aes(x = vec.loc,
                  ymin = ldte.ra -1.96*ldte.ra.se,
                  ymax = ldte.ra +1.96*ldte.ra.se),
              fill = cb_colors[5], alpha = .4)+
  geom_line( aes(vec.loc, ldte.ra), color = cb_colors[5]) +
  theme_bw() +
  #xlim(0, 200) +
  scale_x_continuous(breaks = seq(0,15,by=1), limit=c(0-0.5,15+0.5)) +
  geom_hline(yintercept=0, color="black", size=0.1, alpha = 0.3) +
  labs(title = "",
       x= "Number of ED visits", y="DTE") +
  theme(axis.text.x = element_text(hjust=0.5),
        axis.text = element_text(size = 10),
        axis.title = element_text(size = 16, face = "bold"),
        plot.title = element_text(size = 16, face = "bold"),
        legend.text = element_text(size = 14, face = "bold"),
        legend.title = element_text(size = 16, face = "bold"),
        strip.text = element_text(size = 14, face = "bold"))

ggsave("./result/Oregon_ED_DTE_adj.pdf", width=5, height =3)  ## save 
ggsave("./result/Oregon_ED_DTE_adj.png", width=5, height =3)  ## save 


##------------------------------------------------------------------------------
## Plot PTE (simple)
##------------------------------------------------------------------------------
y.max = max(max(lpte + 2*lpte.se), max(lpte.ra + 2*lpte.ra.se)) + 1e-5
y.min = min(min(lpte - 2*lpte.se), min(lpte.ra - 2*lpte.ra.se)) - 1e-5

ggplot() +
  geom_bar(aes(vec.loc, lpte), stat = "identity", color= cb_colors[4], fill=cb_colors[4]) +
  geom_errorbar(aes(x= vec.loc,
                    ymin = lpte - 1.96*lpte.se,
                    ymax = lpte + 1.96*lpte.se),
                    width= 0.5                   # Width of the error bars
                    #position=position_dodge(.9)
  ) +
  ylim(y.min, y.max) +
  geom_hline(yintercept=0, color="black", size=0.01, alpha = .7) +
  theme_bw() +
  labs(x= "Number of doctor visits", y="PTE")  +
  scale_x_continuous(breaks = seq(0,15,by=1), limit=c(0-0.5,15+0.5)) +
  theme(axis.text.x = element_text(hjust=0.5),
        axis.text = element_text(size = 10),
        axis.title = element_text(size = 16, face = "bold"),
        plot.title = element_text(size = 16, face = "bold"),
        legend.text = element_text(size = 14, face = "bold"),
        legend.title = element_text(size = 16, face = "bold"),
        strip.text = element_text(size = 14, face = "bold"))

ggsave("./result/Oregon_ED_PTE_simple.pdf", width=5, height =3)  ## save
ggsave("./result/Oregon_ED_PTE_simple.png", width=5, height =3)  ## save 


##------------------------------------------------------------------------------
## Plot PTE (adjusted)
##------------------------------------------------------------------------------
ggplot( ) +
  geom_bar(aes(vec.loc, lpte.ra), stat = "identity", color= cb_colors[5], fill=cb_colors[5]) +
  geom_errorbar(aes(x= vec.loc,
                    ymin = lpte.ra - 1.96*lpte.ra.se,
                    ymax = lpte.ra + 1.96*lpte.ra.se),
                width= 0.5                   # Width of the error bars
                #position=position_dodge(.9)
  ) +
  ylim(y.min, y.max) +
  geom_hline(yintercept=0, color="black", size=0.01, alpha = .7) +
  theme_bw() +
  labs(x= "Number of doctor visits", y="PTE")  +
  scale_x_continuous(breaks = seq(0,15,by=1), limit=c(0-0.5, 15+0.5))+
  theme(axis.text.x = element_text( hjust=0.5),
        axis.text = element_text(size = 10),
        axis.title = element_text(size = 16, face = "bold"),
        plot.title = element_text(size = 16, face = "bold"),
        legend.text = element_text(size = 14, face = "bold"),
        legend.title = element_text(size = 16, face = "bold"),
        strip.text = element_text(size = 14, face = "bold"))

ggsave("./result/Oregon_ED_PTE_adj.pdf", width=5, height =3) ## save
ggsave("./result/Oregon_ED_PTE_adj.png", width=5, height =3) ## save


# Save results as tables
table_dte = round( rbind(ldte, ldte.se, ldte.ra, ldte.ra.se, 100*(1-ldte.ra.se/ldte.se)),4)
table_pte = round( rbind(lpte, lpte.se, lpte.ra, lpte.ra.se, 100*(1-lpte.ra.se/lpte.se)),4)

xtable(table_dte, digits = 4)
xtable(table_pte, digits = 4)




