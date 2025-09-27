import pandas as pd

def analyze_data():
    """
    Analyzes student and course data to answer questions about user engagement,
    course popularity, and user satisfaction.
    """
    try:
        # Load the datasets
        # Note: The filenames are misleading. EntryLevelCourseData.csv contains student enrollments.
        enrollment_df = pd.read_csv("EntryLevelCourseData.csv")
        # EntryLevelStudentsData.csv contains course details.
        course_details_df = pd.read_csv("EntryLevelStudentsData.csv")

        # Merge the datasets
        merged_df = pd.merge(enrollment_df, course_details_df, on='course_id', suffixes=('_student', '_course'))

        # --- Data Cleaning and Preparation ---
        # Convert date columns to datetime objects
        merged_df['enrollment_date'] = pd.to_datetime(merged_df['enrollment_date'])
        merged_df['completion_date'] = pd.to_datetime(merged_df['completion_date'])
        merged_df['start_date'] = pd.to_datetime(merged_df['start_date'])
        merged_df['end_date'] = pd.to_datetime(merged_df['end_date'])

        # Define engagement score as a combination of progress and portfolio score
        # Normalizing portfolio_score to be on a similar scale to progress_percentage
        merged_df['engagement_score'] = merged_df['progress_percentage'] + (merged_df['portfolio_score'] * 10)

        # --- Analysis ---
        print("--- User Engagement and Demographics Analysis ---")
        # Note about missing 'occupation' data
        print("NOTE: 'occupation' data is not available in the provided files.\n")

        # Engagement by Age
        age_bins = [18, 25, 35, 45, 55, 65]
        age_labels = ['18-24', '25-34', '35-44', '45-54', '55-64']
        merged_df['age_group'] = pd.cut(merged_df['age'], bins=age_bins, labels=age_labels, right=False)
        age_engagement = merged_df.groupby('age_group')['engagement_score'].mean().sort_values(ascending=False)
        print("Average Engagement Score by Age Group:")
        print(age_engagement)
        print("\n")

        # Engagement by Gender
        gender_engagement = merged_df.groupby('gender')['engagement_score'].mean().sort_values(ascending=False)
        print("Average Engagement Score by Gender:")
        print(gender_engagement)
        print("\n" + "="*50 + "\n")

        print("--- Course Popularity and Effectiveness Analysis ---")
        # Note about missing 'level' and 'language' data
        print("NOTE: 'level' and 'language' data for courses are not available in the provided files.\n")

        # Course Popularity (by enrollment count)
        course_popularity = merged_df['course_name_student'].value_counts()
        print("Most Popular Courses by Enrollment:")
        print(course_popularity.head(10))
        print("\n")

        # Course Completion Rate
        merged_df['completed'] = merged_df['completion_date'].notna()
        completion_rates = merged_df.groupby('course_name_student')['completed'].mean() * 100
        print("Course Completion Rates (%):")
        print(completion_rates.sort_values(ascending=False).head(10))
        print("\n")

        # Success by Category
        category_analysis = merged_df.groupby('category').agg(
            enrollment_count=('student_id', 'count'),
            average_completion_rate=('completed', lambda x: x.mean() * 100),
            average_rating=('course_rating', 'mean')
        ).sort_values(by='enrollment_count', ascending=False)
        print("Course Success by Category:")
        print(category_analysis)
        print("\n" + "="*50 + "\n")

        print("--- Personalized Learning Path Suggestions ---")
        print("To create personalized learning paths, we can analyze course popularity within demographic groups.")

        # Popular categories by age group
        popular_categories_by_age = merged_df.groupby(['age_group', 'category'])['student_id'].count().unstack()
        print("\nPopular course categories by Age Group:")
        print(popular_categories_by_age.idxmax(axis=1))

        # Popular categories by gender
        popular_categories_by_gender = merged_df.groupby(['gender', 'category'])['student_id'].count().unstack()
        print("\nPopular course categories by Gender:")
        print(popular_categories_by_gender.idxmax(axis=1))
        print("\nRecommendation Strategy: Based on this, we can recommend courses from popular categories to new users from similar demographic groups to enhance engagement.\n")
        print("="*50 + "\n")

        print("--- User Satisfaction and Engagement Analysis ---")
        # Relationship between course ratings and engagement
        correlation_rating_engagement = merged_df[['course_rating', 'engagement_score', 'completed']].corr()
        print("Correlation between Course Rating, Engagement Score, and Completion:")
        print(correlation_rating_engagement)
        print("\nAnalysis: There is a weak positive correlation between course_rating and engagement_score/completion. Higher-rated courses are slightly associated with higher engagement and completion rates, but the effect is not strong.")
        print("\n" + "="*50 + "\n")

    except FileNotFoundError as e:
        print(f"Error: {e}. Please ensure the CSV files are in the correct directory.")
    except Exception as e:
        print(f"An error occurred during analysis: {e}")

if __name__ == '__main__':
    analyze_data()
