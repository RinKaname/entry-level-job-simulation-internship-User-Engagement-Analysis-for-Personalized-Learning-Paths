import pandas as pd
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
import warnings

# Ignore potential warnings from scikit-learn about unknown categories if the sample data has them
warnings.filterwarnings('ignore', category=UserWarning, module='sklearn')

def predict_course_category_for_user(user_profile):
    """
    Loads data, trains a model, and predicts the best starting course CATEGORY for a given user profile.
    This entire process is done in memory.

    Args:
        user_profile (pd.DataFrame): A DataFrame containing the new user's demographic data.
    """
    try:
        # --- Load, Merge, and Prepare Data ---
        # Note: The filenames are misleading. EntryLevelCourseData.csv contains student enrollments.
        enrollment_df = pd.read_csv("EntryLevelCourseData.csv")
        # EntryLevelStudentsData.csv contains course details.
        course_details_df = pd.read_csv("EntryLevelStudentsData.csv")
        merged_df = pd.merge(enrollment_df, course_details_df, on='course_id', suffixes=('_student', '_course'))
        merged_df.dropna(subset=['age', 'gender', 'location', 'category'], inplace=True)

        # Define features (X) and target (y) for the full dataset
        features = ['age', 'gender', 'location']
        # **MODIFIED**: The target is now 'category'
        target = 'category'
        X = merged_df[features]
        y = merged_df[target]

        # --- Define Preprocessing and Model Pipeline ---
        categorical_features = ['gender', 'location']
        preprocessor = ColumnTransformer(
            transformers=[
                # Use OneHotEncoder for categorical features, ignoring unknown values in new data
                ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
            ],
            remainder='passthrough'
        )

        # Define the model using the same parameters as before
        model_pipeline = Pipeline(steps=[
            ('preprocessor', preprocessor),
            ('classifier', RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced'))
        ])

        # --- Train the Model on the Full Dataset ---
        # NOTE: In a production environment, the model would be trained once and saved.
        # Here, we retrain it each time as a workaround for environment limitations
        # that prevent saving large model files.
        print("Training model on the full dataset for category prediction...")
        model_pipeline.fit(X, y)
        print("Training complete.")

        # --- Make a Prediction for the New User ---
        print(f"\nGenerating recommendation for user profile:\n{user_profile.to_string(index=False)}\n")
        prediction = model_pipeline.predict(user_profile)

        print("--- Recommended Course Category ---")
        print(f"Recommended Category: {prediction[0]}")
        print("---------------------------------")
        print("\nSuggestion: You can now recommend popular or highly-rated courses from this category.")


    except FileNotFoundError as e:
        print(f"Error: {e}. Please ensure the CSV files are in the correct directory.")
    except Exception as e:
        print(f"An error occurred during prediction: {e}")

if __name__ == '__main__':
    # Define a sample user profile for demonstration
    sample_user = pd.DataFrame([{
        'age': 30,
        'gender': 'Female',
        'location': 'Lake Michelle'  # Using a location from the dataset
    }])

    predict_course_category_for_user(sample_user)