# Fairness_PreProcessing
FairCreate is a preprocessing framework for fairness-aware ML that generates quality-constrained synthetic data to address class imbalance and biased labels. It uses Mahalanobis-distance parent selection and parent-centric interpolation to improve group fairness while preserving the statistical structure of the original dataset.
Algorithm: FairCreate

Input:
    Dataset D
    Protected attribute A
    Number of random runs R

Output:
    Classification and fairness metrics

for each dataset D do

    Load dataset
    Normalize features

    for each random seed do

        Split D into training and testing sets

        --------------------------------------------------
        Step 1: Baseline Evaluation
        --------------------------------------------------
        Train a Logistic Regression classifier
        Evaluate performance and fairness on the test set
        Store baseline metrics

        --------------------------------------------------
        Step 2: Situation Testing
        --------------------------------------------------
        Apply Situation Testing to the training data
        Remove instances whose predictions change after
        flipping the protected attribute

        --------------------------------------------------
        Step 3: Dataset Balancing
        --------------------------------------------------
        Divide the training data into four groups based on

            (Protected = 0, Label = 0)
            (Protected = 0, Label = 1)
            (Protected = 1, Label = 0)
            (Protected = 1, Label = 1)

        Determine the largest subgroup

        while any subgroup is smaller than the largest do

            Generate synthetic samples using FairCreate
            Add the generated samples to that subgroup

        end while

        --------------------------------------------------
        Step 4: Post-generation Situation Testing
        --------------------------------------------------
        Apply Situation Testing again
        Remove remaining biased instances

        --------------------------------------------------
        Step 5: Model Evaluation
        --------------------------------------------------
        Train Logistic Regression on the processed dataset
        Evaluate accuracy, precision, recall, F1-score,
        AOD, EOD, SPD, and DI
        Store processed metrics

    end for

    Compute the median value of every metric
    Save the results

end for
