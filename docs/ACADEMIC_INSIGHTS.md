# Academic findings and dataset provenance

## Core CareerPath dataset

The original synthetic file contains 804 rows. Range checks and duplicate removal yield 800 students, 14 columns, and 48 incomplete cells. The final descriptive export fills 16 missing SQL values, 16 cloud values and 16 interests. All 800 rows and all eight career categories remain available. Training continues using the original data with imputation fitted inside each fold.

- Each category contains 100 examples by design. This balance is a simulation choice and cannot measure actual demand.
- Average problem-solving level is 3.255 out of 5, the highest of the 11 measured skills. Web development averages 1.580, the lowest. The selected rubric and generator influence these distributions.
- AI Engineer examples average 3.86 in ML and Full-Stack Developer examples average 3.59 in web skills. The simulated role templates explain this separation.
- The two PCA components explain approximately 42.6% of the standardised numerical variance.
- Random Forest has test accuracy 68.13% and five-fold macro F1 70.90%. Decision Tree has test accuracy 56.88% and mean validation F1 54.51%. The forest's training accuracy of 99.38% suggests overfitting. Class labels are simulated; these metrics cannot validate career suitability.

## Supplementary Kaggle dataset

Source: DevilDyno, [Computer Science Students Career Prediction](https://www.kaggle.com/datasets/devildyno/computer-science-students-career-prediction), file cs_students.csv.

The downloadable original has 180 fictional student profiles, 12 columns, zero missing values and zero exact duplicate rows. It includes GPA, three categorical skill fields, project history and intended career. It does not support the core 11-skill rubric. The cleaned derivative keeps eight fields and excludes names, student IDs, gender and age. GPA is validated on a 0–4 scale. Its labels describe aspirations and appear in 33 categories.

- Web Developer is the most common aspiration (19 of 180), followed by Information Security Analyst and Mobile App Developer (17 each).
- SQL has 79 Strong ratings, compared with Python (70) and Java (69). These are descriptive counts from fictional profiles.
- The external sample provides a useful illustration of data sourcing and schema assessment. It cannot validate the core eight-career classifier, and the two datasets are analysed independently.

## Files and license

- data/kaggle_cs_students.csv is the original unmodified CSV obtained via Kaggle's public download endpoint.
- data/kaggle_cleaned.csv is the derivative produced by src/final_dataset.py.
- Both are provided under the source's [Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International license](https://creativecommons.org/licenses/by-nc-sa/4.0/), as recorded in Kaggle metadata. Attribution: DevilDyno. Changes to the derivative: removal of four columns, identifier deduplication, GPA checks and string cleanup. The license applies to the dataset and its derivative, which are included for academic use.
- data/students.csv and data/final_dataset.csv remain CareerPath's original generated educational data.

Run python -m src.final_dataset from the project directory to regenerate the exports.
