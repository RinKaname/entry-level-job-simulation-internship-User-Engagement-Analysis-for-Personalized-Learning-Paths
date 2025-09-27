import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import joblib

def train_recommendation_model():
    """
    This function loads the student and course data, preprocesses it,
    and trains a classification model to recommend a course CATEGORY based on user demographics.
    The trained model is then evaluated.
    """
    try:
        # Load the datasets
        # Note: The filenames are misleading. EntryLevelCourseData.csv contains student enrollments.
        enrollment_df = pd.read_csv("EntryLevelCourseData.csv")
        # EntryLevelStudentsData.csv contains course details.
        course_details_df = pd.read_csv("EntryLevelStudentsData.csv")
        merged_df = pd.merge(enrollment_df, course_details_df, on='course_id', suffixes=('_student', '_course'))

        # --- Data Preparation ---
        # Drop rows with missing values in our feature/target columns for simplicity.
        merged_df.dropna(subset=['age', 'gender', 'location', 'category'], inplace=True)

        # Define features (X) and target (y)
        features = ['age', 'gender', 'location']
        # **MODIFIED**: The target is now 'category' for a more robust prediction
        target = 'category'
        X = merged_df[features]
        y = merged_df[target]

        # Split the data into training and testing sets, stratifying by the new target
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

        # --- Preprocessing and Model Pipeline ---
        # Define a preprocessor to handle categorical features
        categorical_features = ['gender', 'location']
        preprocessor = ColumnTransformer(
            transformers=[
                ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
            ],
            remainder='passthrough'  # Keep the 'age' column
        )

        # Create a pipeline that combines preprocessing with the classifier
        model_pipeline = Pipeline(steps=[
            ('preprocessor', preprocessor),
            ('classifier', RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced'))
        ])

        # --- Model Training ---
        print("Training the course category recommendation model...")
        model_pipeline.fit(X_train, y_train)
        print("Model training complete.")

        # --- Model Evaluation ---
        y_pred = model_pipeline.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        print(f"\nModel Accuracy on the test set: {accuracy:.2%}")
        print("This confirms the model can be trained and evaluated successfully in memory.")

    except FileNotFoundError as e:
        print(f"Error: {e}. Please ensure the CSV files are in the correct directory.")
    except Exception as e:
        print(f"An error occurred during model training: {e}")

if __name__ == '__main__':
    train_recommendation_model()