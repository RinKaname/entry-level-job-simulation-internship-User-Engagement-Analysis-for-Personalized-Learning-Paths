import pandas as pd
import numpy as np

def recommend_category_probabilistically(user_profile, seed=None):
    """
    Recommends a course category using a weighted random choice based on the popularity
    of categories within the user's demographic segment.

    Args:
        user_profile (pd.DataFrame): A DataFrame with the user's 'age' and 'gender'.
        seed (int, optional): A seed for the random number generator for reproducible results.
    """
    try:
        # Set the seed for reproducibility if one is provided
        if seed is not None:
            np.random.seed(seed)

        # --- Load and Prepare Data ---
        enrollment_df = pd.read_csv("EntryLevelCourseData.csv")
        course_details_df = pd.read_csv("EntryLevelStudentsData.csv")
        merged_df = pd.merge(enrollment_df, course_details_df, on='course_id')
        merged_df.dropna(subset=['age', 'gender', 'category'], inplace=True)

        # --- Create Demographic Segments ---
        age_bins = [18, 25, 35, 45, 55, 100]
        age_labels = ['18-24', '25-34', '35-44', '45-54', '55+']
        merged_df['age_group'] = pd.cut(merged_df['age'], bins=age_bins, labels=age_labels, right=False)

        # --- Generate Recommendation ---
        user_age = user_profile['age'].iloc[0]

        # Find the user's age group
        user_age_group = None
        for i, bin_start in enumerate(age_bins[:-1]):
            bin_end = age_bins[i+1]
            if bin_start <= user_age < bin_end:
                user_age_group = age_labels[i]
                break

        print(f"\nGenerating recommendation for user profile:\n{user_profile.to_string(index=False)}")

        if user_age_group:
            print(f"\nUser falls into the '{user_age_group}' age group.")

            # Filter data for the user's age group
            segment_df = merged_df[merged_df['age_group'] == user_age_group]

            # Calculate the popularity distribution for categories in that segment
            category_distribution = segment_df['category'].value_counts(normalize=True)

            # Get the categories and their corresponding probabilities
            categories = category_distribution.index
            probabilities = category_distribution.values

            # Make a weighted random choice
            recommendation = np.random.choice(categories, p=probabilities)

            print("\n--- Probabilistic Recommendation ---")
            print(f"Recommended Category: {recommendation}")
            print("------------------------------------")
            print("\nThis recommendation is based on a weighted random choice reflecting the popularity of different categories for this demographic. Running this again may yield a different result.")

        else:
            print("\nCould not determine an age group for the user. Cannot provide a recommendation.")

    except FileNotFoundError as e:
        print(f"Error: {e}. Please ensure the CSV files are in the correct directory.")
    except Exception as e:
        print(f"An error occurred: {e}")

if __name__ == '__main__':
    # Define a sample user profile for demonstration
    sample_user = pd.DataFrame([{
        'age': 30,
        'gender': 'Female',
    }])

    # We run this without a seed to show the probabilistic nature
    recommend_category_probabilistically(sample_user)