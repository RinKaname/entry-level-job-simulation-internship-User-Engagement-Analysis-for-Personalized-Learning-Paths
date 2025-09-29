import pandas as pd

def recommend_category_by_analysis(user_profile):
    """
    Recommends a course category based on the most popular choice for the user's demographic segment.

    Args:
        user_profile (pd.DataFrame): A DataFrame with the user's 'age' and 'gender'.
    """
    try:
        # --- Load and Prepare Data ---
        enrollment_df = pd.read_csv("EntryLevelCourseData.csv")
        course_details_df = pd.read_csv("EntryLevelStudentsData.csv")
        merged_df = pd.merge(enrollment_df, course_details_df, on='course_id')
        merged_df.dropna(subset=['age', 'gender', 'category'], inplace=True)

        # --- Create Demographic Segments ---
        age_bins = [18, 25, 35, 45, 55, 100] # Extend to 100 to include all ages
        age_labels = ['18-24', '25-34', '35-44', '45-54', '55+']
        merged_df['age_group'] = pd.cut(merged_df['age'], bins=age_bins, labels=age_labels, right=False)

        # --- Determine Most Popular Category for Each Segment ---
        # We'll prioritize age, as it showed clearer patterns in the initial analysis.
        # This calculates the most frequent category for each age group.
        popularity_by_age = merged_df.groupby('age_group')['category'].agg(lambda x: x.mode()[0]).reset_index()
        popularity_by_age.rename(columns={'category': 'recommended_category'}, inplace=True)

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
            # Find the recommendation for that age group
            recommendation = popularity_by_age[popularity_by_age['age_group'] == user_age_group]['recommended_category'].iloc[0]
            print(f"\nUser falls into the '{user_age_group}' age group.")
            print("--- Recommended Course Category ---")
            print(f"Recommended Category: {recommendation}")
            print("---------------------------------")
            print("\nThis recommendation is based on the most popular category for this demographic.")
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

    recommend_category_by_analysis(sample_user)