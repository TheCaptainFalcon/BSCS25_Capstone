# Health Insurance Premium Prediction System Capstone

This model uses the Random Forest Regression algorithm and is further optimized using stratified k-fold cross-validation and hyperparameter tuning.

## Disclaimer:

This capstone is derived and added on from aspects of the previous class: Advanced AI/ML.

Much of the same instructions/information has been copied and pasted here to serve as documentation for the repo.

For the technical writeup look for the doc file itself.

Also, official class names have been intentionally redacted to make this repo more difficult to find for those looking to plagiarize this information for the classes. 

Unfortunately, the questions still have to be provided to establish context for the writeup. 

## Program Requirements (Software/Hardware):

<strong>Software:</strong>

• Python v3.8+

• pip (package management)

<strong>Libraries:</strong>

• pandas

• numpy

• scikit-learn

• scipy

• matplotlib

• seaborn

<strong>Hardware:</strong>

• CPU: Multi-core processor is recommended

• RAM: 8GB+

• Storage: Enough to house Python, the libraries, and the dataset.

## Installation Instructions

1. Clone the repository using HTTPS or SSH.

2. Install Python and choose your specific OS for your device
    > https://www.python.org/downloads/

3. Install the libraries by running this command in your terminal:
    > pip install pandas numpy scikit-learn scipy matplotlib seaborn

4. To execute the program run this command in your terminal:
    > python main.py

## Program Execution
** Note: Preprocessing occurs in the form of binary encoding for categorical data. Data cleaning processes are commented out, as it is not needed for the dataset.

1. The medical_insurance.csv data will be loaded, prepped, and split.
2. The data will be used to train the base model using Random Forest Regression.
3. The base model will output the evaluation metrics based on its:
    > Mean squared Error - This is the average of squared differences between predicted and actual premiums

    > Relative Root Mean Squared Error - This is the error based on the average premiums (in %)

    > Mean Absolute Error - This is the average absolute difference between predicted and actual premiums

    > Relative Mean Absolute Error - This is the average absolute error of average premium (in %)

    > R^2 Score - This is the variance in premiums explained by the model

4. Stratified K-Fold Cross Validation will be used on the base model and output the new evaluation metrics under those standards.
5. Hyperparameter tuning will further optimize the skfold model above and output the new evaluation metrics as "optimized model."
6. Data visualization will be shown in 3 forms:
    > feature importance - This shows which features influence insurance premium costs the most

    > partial dependence - This shows how each factor affects premiums while accounting for the rest

    > categorical distribution - This show how premiums vary across different categorical (sex, region, etc.) groups.

7. Reference the outputted evaluation_metrics.txt file to see the performance of the model in each phase.

## Brainstorming and Process context:
During the testing phase, the dataset did not have any missing values, null values, or massive outliers. One of the only things that the dataset required was how to handle the categorical variables (sex, smoker, region). These were encoded based on the number of keys for each variable.

It was observed that stratified k-fold cross-validation was an ideal technique to implement for cross-validation, as insurance premiums tend to have a right-skewed distribution, and the technique would preserve the target distribution. As risk factors, including smoker status, can affect premium costs immensely, it would ensure that each fold contained a similar proportion of smokers/non-smokers when splitting the data. In effect, this would produce a consistent distribution of premium values across folds, compared to random splitting.

When implementing the hyperparameter tuning stage, Randomized Search was used as it would have been computationally efficient compared to something more rigorous, such as Grid Search. As specific parameter values didn't need testing and variables didn't require evaluations of every combination, it seemed better to utilize Randomized Search.

Experimenting with different parameter ranges was needed, as initially the model performed worse than the model using skfold, but better than the base model. In order to determine the cause for the deterioration of the metrics, comparisons between the training and testing scores of each model were made. This also included the widening to narrowing of tree values, minimum sampling, depth, node splitting, and bootstrapping within the parameter space of the Random Forest model.

As for the data visualization section, feature importance analysis (1st graph) showcased how smoking status was the dominant feature in guiding the prediction of premium costs. This means that the significant premium difference is justified between smokers vs non-smokers. This also helps insurance companies focus their risk assessment on the most relevant factors and provide transparency to customers on what drives the premium costs.

Partial dependence plots show the non-linear relationships of exactly how much the premium increases with each additional year of age or BMI point. This is used to aid in pricing transparency and policy setting, while also identifying potential thresholds where risk factors dramatically increase costs. Based on the first chart and this chart, we can clearly see the trend of how steep smoking affects premium cost distribution, compared to the rest of the risk factors/variables.

The categorical distribution charts show the differences between premium distribution between males vs females, the smokers vs non-smokers, and the premium cost variation in different regions. These help to identify potential pricing variances across demographic groups, outliers, or insights into market segmentation.

## Evaluation Results Comparison
Base Model vs Optimized Model

| Evaluation Metric                | Base Model   | Optimized Model | Improvement |
| -------------------------------- | ------------ | --------------- | ----------- |
| Mean Squared Error               | 7134881.4126 | 151930.8888     | 97.9%       |
| Root Mean Squared Error:         | 2671.1199    | 389.7831        | 85.4%       |
| Relative Root Mean Squared Error | 0.2101       | 0.0307          | 85.4%       |
| Mean Absolute Error              | 1244.5454    | 60.2450         | 95.2%       |
| Relative Mean Absolute Error     | 0.0979       | 0.0047          | 95.2%       |
| R^2 Score                        | 0.9473       | 0.9989          | 5.5%        |

### What this means:

• The average prediction error is now $60 per premium value.

• Errors are 0.0047 or 0.47% bound relative to the premium value.

• The model explains 99.89% of premium price variation.