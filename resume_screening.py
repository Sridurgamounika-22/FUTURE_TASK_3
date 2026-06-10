from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Job description
job_description = """
Python, Machine Learning, Data Analysis, SQL, NLP
"""

# Sample resumes
resumes = [
    "Python developer with ML and data analysis skills",
    "Frontend developer with HTML CSS JavaScript",
    "Data scientist skilled in Python and NLP",
    "Java backend developer with database experience"
]

# Combine
documents = [job_description] + resumes

# Vectorization
vectorizer = TfidfVectorizer()
tfidf_matrix = vectorizer.fit_transform(documents)

# Similarity calculation
scores = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:]).flatten()

# Ranking
ranked = sorted(list(enumerate(scores)), key=lambda x: x[1], reverse=True)

print("\n--- Candidate Ranking ---")
for rank, (idx, score) in enumerate(ranked, start=1):
    print(f"\nRank {rank}")
    print("Score:", round(score, 2))
    print("Resume:", resumes[idx])

# Skill gap
print("\n--- Skill Gap ---")
required = set(job_description.lower().split(","))
for r in resumes:
    skills = set(r.lower().split())
    missing = required - skills
    print("\nResume:", r)
    print("Missing skills:", missing)