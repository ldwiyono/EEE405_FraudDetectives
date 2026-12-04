# Naive Bayes Summary
The Naive Bayes classifier is well-suited to problems without many correlated features, since training it is fast and computationally inexpensive. However, in a problem like the present one (classification of IEEE-CIS fraud data) where features tend to be highly correlated, its classifications are simplistic and crude. None of the leading models submitted to the original Kaggle competition in 2019 used it as a major component of their approach, and the below results justify that decision. Varying weights given to the categorical and numerical features produced almost no difference in the final ROC-AUC scores. These results are complicated by experimental error which the present author takes full responsibility for (e.g. mis-pipelining certain numerical features as categorical, making use of composite features better suited to Logistic Regression), but the underlying underperformance of the model is too blatant to ignore. Ultimately, the Naive Bayes classifier is best suited to well-understood and tightly-curated problems like the Iris dataset.
|Iteration|Change|Public Score| Private Score|
|--|--|--|--|
|1|Initial Model|0.822282|0.747754|
|2|Bernoulli only|0.822382|0.747754|
|3|Equal weighting|0.822382|0.747754|

