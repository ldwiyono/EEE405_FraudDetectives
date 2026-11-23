# Logistic Regression Summary

- I started with six transaction features. Fraud made up only **3.5%** of the labeled data, so the first model reached **96.57% validation accuracy** while flagging zero fraud cases. I used ROC-AUC to compare how well the models ranked risky transactions.
- I split the data by time. The earliest **70%** trained the model, the next **15%** helped me choose the model and its fraud cutoff, and the last **15%** served as the local test.
- I improved the model in stages. These are the validation ROC-AUC scores after each round.
  - **Transaction counts — 0.8293.** I added more counting features and used a log transform to reduce the effect of unusually large counts and amounts.
  - **Card, address, and email categories — 0.8479.** I added card codes, address codes, and email domains so the model could learn different weights for different categories.
  - **Timing, distance, and earlier activity — 0.8886.** I added features such as how long ago a related transaction happened and how the current amount compared with earlier amounts.
  - **Anonymized V features — 0.8917.** The dataset provides 339 numerical columns named V1 through V339. Using only the training data, I picked the 60 whose value ranges were most strongly linked with fraud. I turned those ranges into indicators so the model could learn a different weight for each range.
  - **Product-specific amount and count ranges — 0.8931.** I let the same amount or count range contribute differently depending on the product category.

## Results

| Model version                                | Evaluation          |            ROC-AUC |
| -------------------------------------------- | ------------------- | -----------------: |
| Initial six-feature baseline, trained on 70% | Local validation    |             0.7531 |
| Original selected model, trained on 70%      | Local validation    |   **0.8931** |
| Original selected model, trained on 70%      | Local held-out test |   **0.8710** |
| Latest model, retrained on 100%              | Kaggle public test  |           0.903327 |
| Latest model, retrained on 100%              | Kaggle private test | **0.877637** |

For Kaggle, I retrained the selected model on all **590,540** labeled transactions. The private ROC-AUC rose from **0.856850** with 70% of the labeled data to **0.877637** with all of it.

On the local test, the model trained on 70% caught **1,334 of 3,083 fraud cases (43%)** and flagged **1,269 legitimate transactions** at the cutoff chosen on validation.
