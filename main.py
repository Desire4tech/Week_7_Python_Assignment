
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Load the Iris dataset from a public URL
try:
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/iris/iris.data"
    columns = ['sepal_length', 'sepal_width', 'petal_length', 'petal_width', 'species']
    df = pd.read_csv(url, header=None, names=columns)
    print("Dataset loaded successfully.")
except Exception as e:
    print(f"Error loading dataset: {e}")
    # If the URL fails, try a local file or a built-in one
    from sklearn.datasets import load_iris
    iris = load_iris()
    df = pd.DataFrame(data=np.c_[iris['data'], iris['target']],
                      columns=iris['feature_names'] + ['species'])
    df['species'] = df['species'].astype(int).map({0: 'setosa', 1: 'versicolor', 2: 'virginica'})
    print("Loaded dataset from scikit-learn.")


# Display the first few rows
print("\nFirst 5 rows of the dataset:")
print(df.head())

# Check data types and missing values
print("\nDataset Info:")
df.info()

# Clean the dataset (in this case, there are no missing values, so this step confirms it)
# We can check for NaNs and drop them if they exist
missing_values = df.isnull().sum()
if missing_values.sum() > 0:
    print("\nMissing values detected. Dropping rows with missing values.")
    df.dropna(inplace=True)
else:
    print("\nNo missing values found. Dataset is clean.")
    
# Compute basic statistics of numerical columns
print("\nBasic Statistics of the dataset:")
print(df.describe())

# Group by 'species' and compute the mean of 'petal_length'
mean_petal_length_by_species = df.groupby('species')['petal_length'].mean()
print("\nMean Petal Length per Species:")
print(mean_petal_length_by_species)

# Identify patterns
print("\nAnalysis Findings:")
print("The 'describe' method shows a clear difference in the mean values of numerical features across the dataset, suggesting that the different species have distinct physical characteristics.")
print("The grouping analysis confirms this, showing a significant difference in the mean petal length for each species, with 'setosa' having the shortest and 'virginica' having the longest petals.")

# Set the style for plots
sns.set_style("whitegrid")

# Create a figure to hold all subplots
plt.figure(figsize=(15, 12))

# 1. Bar Chart: Average Petal Length per Species
plt.subplot(2, 2, 1) # (rows, columns, plot_number)
sns.barplot(x=mean_petal_length_by_species.index, y=mean_petal_length_by_species.values, palette="viridis")
plt.title('Average Petal Length by Species')
plt.xlabel('Species')
plt.ylabel('Average Petal Length (cm)')
plt.show() # Display the plot separately for a clean output

# 2. Histogram: Distribution of Petal Length
plt.figure(figsize=(15, 12))
plt.subplot(2, 2, 2)
sns.histplot(data=df, x='petal_length', hue='species', kde=True, palette="mako")
plt.title('Distribution of Petal Length')
plt.xlabel('Petal Length (cm)')
plt.ylabel('Frequency')
plt.legend(title='Species')
plt.show()

# 3. Scatter Plot: Sepal Length vs. Petal Length
plt.figure(figsize=(15, 12))
plt.subplot(2, 2, 3)
sns.scatterplot(data=df, x='sepal_length', y='petal_length', hue='species', style='species', palette="deep")
plt.title('Relationship between Sepal Length and Petal Length')
plt.xlabel('Sepal Length (cm)')
plt.ylabel('Petal Length (cm)')
plt.legend(title='Species')
plt.show()

# 4. Line Chart: Trend (Simulated Time Series)
# The Iris dataset doesn't have a time-series component, so we'll simulate one.
# Let's plot the average sepal length over the order of observations.
df['observation_number'] = df.index
df_avg = df.groupby('observation_number')['sepal_length'].mean().reset_index()

plt.figure(figsize=(15, 12))
plt.subplot(2, 2, 4)
sns.lineplot(data=df, x='observation_number', y='sepal_length', hue='species', style='species', ci=None)
plt.title('Simulated Trend: Sepal Length by Observation')
plt.xlabel('Observation Number')
plt.ylabel('Sepal Length (cm)')
plt.legend(title='Species')
plt.show()
