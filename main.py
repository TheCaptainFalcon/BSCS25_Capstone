# data cleaning and manipulation
import pandas as pd
import numpy as np

# used for file pathing
import os

# base model creation
from sklearn.ensemble import RandomForestRegressor

# model optimization
from sklearn.model_selection import StratifiedKFold
from sklearn.model_selection import RandomizedSearchCV
from scipy.stats import randint

# training/testing model
from sklearn.model_selection import train_test_split

# evaluation metrics
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error

# data visualization
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.inspection import PartialDependenceDisplay

class HealthInsPremiumPredictor:
    def __init__(self):
        # original dataset
        self.data = {}
        # copy of the original dataset for manipulation
        self.data_copy = {}
        # random seed value for reproducibility
        self.random_state = 420
        # store and print the model evaluation metrics
        self.models = {}

# ==================== Base Model ====================
        
    # load the dataset through the data attribute and create a copy for data manipulation purposes
    def load_data(self, file_path="medical_insurance.csv"):
        self.data = pd.read_csv(file_path)
        self.data_copy = self.data.copy()

        return self
    
    # prep the data and account for categorical variables
    def prep_data(self):
        df = self.data_copy

        # binary encoding of categorical variables
        df['sex'] = df['sex'].map({'female': 0, 'male': 1})
        df['smoker'] = df['smoker'].map({'no': 0, 'yes': 1})
        df['region'] = df['region'].map({'southwest': 0, 'southeast': 1, 'northwest': 2, 'northeast': 3})

        # prediction target column aka the health insurance premiums
        target_column = "charges"
        # exclude the target column from the features
        features = [column for column in self.data_copy.columns if column != target_column]
        self.x = self.data_copy[features]
        self.y = self.data_copy[target_column]

        return self
    
    # split the data into training and testing sets
    def split_data(self, test_size=0.2):
        self.x_train, self.x_test, self.y_train, self.y_test = train_test_split(self.x, self.y, test_size=test_size, random_state=self.random_state)
        
        return self
    
    # create the base model using RandomForestRegressor
    def create_model(self, n_estimators=100):
        self.base_model = RandomForestRegressor(n_estimators=n_estimators, random_state=self.random_state)
        self.models["base_model"] = self.base_model
        
        return self
    
    # train the model using the training data
    def train_model(self, model_name="base_model"):
        self.models[model_name].fit(self.x_train, self.y_train)
        
        return self
    
    # evaluate the model and output the evaluation metrics
    def evaluate_model(self, model_name ="base_model", output_file="evaluation_metrics.txt"):
        model = self.models[model_name]
            
        # handling the skf cv model
        if model_name == "model_with_stratified_k_fold_cross_validation" and hasattr(self, "skf_cv_metrics"):
            evaluation_metrics = self.skf_cv_metrics

        else:
            model = self.models[model_name]
            y_pred = model.predict(self.x_test)
            mean_target = np.mean(self.y_test)

            # mse related
            mse = mean_squared_error(self.y_test, y_pred)
            rmse = np.sqrt(mse)
            relative_rmse = rmse / mean_target

            # mae related
            mae = mean_absolute_error(self.y_test, y_pred)
            relative_mae = mae / mean_target

            # r2 related
            r2 = r2_score(self.y_test, y_pred)

            evaluation_metrics = {
                "Mean Squared Error": mse,
                "Root Mean Squared Error": rmse,
                "Relative Root Mean Squared Error": relative_rmse,
                "Mean Absolute Error": mae,
                "Relative Mean Absolute Error": relative_mae,
                "R^2 Score": r2
            }
        
        # extract metrics for printing
        mse = evaluation_metrics["Mean Squared Error"]
        rmse = evaluation_metrics["Root Mean Squared Error"]
        relative_rmse = evaluation_metrics["Relative Root Mean Squared Error"]
        mae = evaluation_metrics["Mean Absolute Error"]
        relative_mae = evaluation_metrics["Relative Mean Absolute Error"]
        r2 = evaluation_metrics["R^2 Score"]
        
        print(f"Mean Squared Error: {mse:.4f}")
        print(f'Root Mean Squared Error: {rmse:.4f}')
        print(f'Relative Root Mean Squared Error: {relative_rmse:.4f}')
        print(f'Mean Absolute Error: {mae:.4f}')
        print(f'Relative Mean Absolute Error: {relative_mae:.4f}')
        print(f'R^2 Score: {r2:.4f}')

        evaluation_metrics_output = os.path.isfile(output_file)

        sections = {
            "base_model": "Base Model",
            "model_with_stratified_k_fold_cross_validation": "Model with Stratified K-Fold Cross Validation",
            # this is the base model + the skfold cv + the hyperparameter tuning
            "optimized_model": "Optimized Model"
        }
        
        # create new file if it doesn't exist
        if not evaluation_metrics_output:
            with open(output_file, "w") as f:
                f.write("Evaluation Metrics:\n")
                f.write("====================\n")

        # append to the file
        with open(output_file,"a") as f:
            # dict with model name as key
            f.write(f"\n{sections[model_name]}:\n")
            for key, value in evaluation_metrics.items():
                f.write(f"{key}: {value:.4f}\n")

        # print statements to see if the model is overfitting
        # only used for hyperparameter tuning adjusting
        # training_score = model.score(self.x_train, self.y_train)
        # test_score = model.score(self.x_test, self.y_test)
        # print(f"R^2 on training data: {training_score:.4f}")
        # print(f"R^2 on test data: {test_score:.4f}")
        # print(f"Difference (potential overfitting): {training_score - test_score:.4f}")

        return self
    
# ==================== Cross-Validation ====================

    # stratified k-fold cross-validation
    # insurance has high variance with a right-skewed distribution
    # this will produce consistent results compared to random splitting
    def skfold_cv(self, n_splits=5):

        # create 10 quartile bins
        y_binned = pd.qcut(self.y, q=10, labels=False)

        # init skfold
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=predictor.random_state)

        # metrics for each eval fold
        # these are stored to be used in averaging the metrics across all folds
        fold_metrics = {
            "Mean Squared Error": [],
            "Root Mean Squared Error": [],
            "Relative Root Mean Squared Error": [],
            "Mean Absolute Error": [],
            "Relative Mean Absolute Error": [],
            "R^2 Score": []
        }

        # perform cross-validation
        for i, (train_index, test_index) in enumerate(skf.split(self.x, y_binned)):
            # split data
            x_train_fold, x_test_fold = self.x.iloc[train_index], self.x.iloc[test_index]
            y_train_fold, y_test_fold = self.y.iloc[train_index], self.y.iloc[test_index]

            # create a new model instance for the fold
            stratified_k_fold = RandomForestRegressor(n_estimators=100, random_state=self.random_state)

            # train the model
            stratified_k_fold.fit(x_train_fold, y_train_fold)

            # evaluate the model
            y_pred_fold = stratified_k_fold.predict(x_test_fold)

            # evalulation metrics
            mean_target = np.mean(y_test_fold)
            mse = mean_squared_error(y_test_fold, y_pred_fold)
            rmse = np.sqrt(mse)
            relative_rmse = rmse / mean_target
            mae = mean_absolute_error(y_test_fold, y_pred_fold)
            relative_mae = mae / mean_target
            r2 = r2_score(y_test_fold, y_pred_fold)

            # store the metrics for the fold
            fold_metrics["Mean Squared Error"].append(mse)
            fold_metrics["Root Mean Squared Error"].append(rmse)
            fold_metrics["Relative Root Mean Squared Error"].append(relative_rmse)
            fold_metrics["Mean Absolute Error"].append(mae)
            fold_metrics["Relative Mean Absolute Error"].append(relative_mae)
            fold_metrics["R^2 Score"].append(r2)
        
        # calculate the average metrics across all folds
        average_metrics = {key: np.mean(value) for key, value in fold_metrics.items()}

        # create a new model and train based on the full dataset
        skf_cv_model = RandomForestRegressor(n_estimators=100, random_state=self.random_state)
        skf_cv_model.fit(self.x, self.y)

        # store the model with skf cv results
        self.models["model_with_stratified_k_fold_cross_validation"] = skf_cv_model

        # store metrics used in evaluate model method
        self.skf_cv_metrics = average_metrics
        self.evaluate_model(model_name="model_with_stratified_k_fold_cross_validation")

        return self

# ==================== Hyperparameter Tuning ====================

    # randomized search for hyperparameter tuning
    # implementing 5 folds
    def randomized_search(self, n_iter=100, cv=5):
        parameter_space = {
            'n_estimators': randint(100, 500),
            'max_depth': [5, 10, 15, 20, None],
            'min_samples_split': [2, 3, 4, 5, 6],
            'min_samples_leaf': [1, 2, 3, 4],
            # controls how many features are considered for splitting at each node
            'max_features': ['sqrt', 'log2', None],
            # determines how samples are provided to each tree
            'bootstrap': [True, False]
        }

        # replicate binning done with the stratified k-fold cross-validation method
        y_binned = pd.qcut(self.y, q=10, labels=False)
        # skf model
        skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=self.random_state)
        # base model
        base_model = RandomForestRegressor(random_state=self.random_state)
        
        # init randomized search with the skf
        random_search = RandomizedSearchCV(
            estimator=base_model,
            param_distributions=parameter_space,
            n_iter=n_iter,
            scoring='r2',
            cv=skf.split(self.x, y_binned),
            random_state=self.random_state,
            n_jobs=-1,
        )

        random_search.fit(self.x, self.y)
        
        # get the best parameters
        best_parameters = random_search.best_params_

        # create and train the optimized model
        optimized_model = RandomForestRegressor(**best_parameters, random_state=self.random_state)
        optimized_model.fit(self.x, self.y)

        # store and evaluate the optimized model
        self.models["optimized_model"] = optimized_model
        self.evaluate_model(model_name="optimized_model")

        return self

# ==================== Data Visualization ====================

    def plot_feature_importance(self, model_name="optimized_model"):
        model = self.models[model_name]
        # get the feature importances from the model
        feature_importance = model.feature_importances_

        # create a DataFrame for feature importances and sort in desc
        feature_importance_df = pd.DataFrame({
            'Feature': self.x.columns,
            'Importance': feature_importance
        }).sort_values(by='Importance', ascending=False)

        # bar chart plotting
        plt.figure(figsize=(10, 6))
        sns.barplot(x='Importance', y='Feature', data=feature_importance_df)
        plt.title('Feature Importance')
        plt.tight_layout()
        plt.show()

    # visualize the relationship between the features and charges aka premiums
    def plot_partial_dependence(self, model_name="optimized_model", features=None):
    
        model = self.models[model_name]
        
        # default behavior is to use the top 4 features
        if features is None:
            importances = model.feature_importances_
            top_indices = importances.argsort()[-4:][::-1]
            features = [self.x.columns[i] for i in top_indices]
        
        # create the partial dependence plots
        fig, ax = plt.subplots(2, 2, figsize=(12, 10))
        PartialDependenceDisplay.from_estimator(
            model, self.x, features=features, 
            ax=ax.flatten(), kind='average'
        )
        
        plt.suptitle('Partial Dependence Plots', fontsize=16)
        plt.tight_layout(rect=[0, 0, 1, 1])
        plt.show()

    #  shows how the premiums are distributed across the categorical variables
    def plot_categorical_distributions(self):
   
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        
        # boxplot for sex
        sns.boxplot(x='sex', y='charges', data=self.data, ax=axes[0])
        axes[0].set_title('Premium Distribution by Sex')
        # in line with the binary encoding
        axes[0].set_xticks([0, 1])
        axes[0].set_xticklabels(['Female', 'Male'])
        
        # boxplot for smoker status
        sns.boxplot(x='smoker', y='charges', data=self.data, ax=axes[1])
        axes[1].set_title('Premium Distribution by Smoking Status')
        # binary encoding
        axes[1].set_xticks([0, 1])
        axes[1].set_xticklabels(['Non-Smoker', 'Smoker'])
        
        # boxplot for region
        sns.boxplot(x='region', y='charges', data=self.data, ax=axes[2])
        axes[2].set_title('Premium Distribution by Region')
        # binary encoding
        axes[2].set_xticks([0, 1, 2, 3])
        axes[2].set_xticklabels(['Southwest', 'Southeast', 'Northwest', 'Northeast'])
        
        plt.tight_layout()
        plt.show()

# ==================== EXECUTE/METHOD CALLS ==================== 

predictor = HealthInsPremiumPredictor()
predictor.load_data()

# ==================== Data Cleaning and Manipulation ====================

# # check the data types of the columns
# predictor.data_copy.info()
# # check for null values
# print(predictor.data_copy.isnull().sum())
# # check for duplicates
# print(predictor.data_copy.duplicated().sum())
# # check for valid age ranges
# print(f"Age range: {predictor.data_copy['age'].min()} - {predictor.data_copy['age'].max()}")
# # check for valid bmi ranges
# print(f"BMI range: {predictor.data_copy['bmi'].min()} - {predictor.data_copy['bmi'].max()}")
# # realistic chiildren ranges
# print(f"Children range: {predictor.data_copy['children'].min()} - {predictor.data_copy['children'].max()}")

# ==================== EXECUTE/METHOD CALLS CONTINUED ==================== 

# clear the previous evalutation_metrics results from output file
if os.path.exists("evaluation_metrics.txt"):
    os.remove("evaluation_metrics.txt")

# base model creation and evaluation
print("==========================================")
print("Evaluation Metrics with Base Model:")
print("---------------------------------")
predictor.prep_data().split_data().create_model().train_model().evaluate_model()
print("==========================================\n")

# stratified k-fold cross validation technique
print("Evaluation Metrics with Stratified K-Fold Cross Validation:")
print("---------------------------------")
predictor.skfold_cv()
print("==========================================\n")

# hyperparameter tuning using randomized search (optimized model)
print("Evaluation Metrics with Optimized Model:")
print("---------------------------------")
predictor.randomized_search(n_iter=100)
print("==========================================\n")

# data vizualization methods
predictor.plot_feature_importance()
predictor.plot_partial_dependence()
predictor.plot_categorical_distributions()