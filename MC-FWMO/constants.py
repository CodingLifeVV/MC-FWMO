

DataSet_MERGE = ['balance', 'cleveland', 'contraceptive', 'dermatology', 'dna', 'Dry_Bean', 'flare',
                  'hungarian', 'Laryngeal', 'led7digit', 'LEV', 'page-blocks','yeast',
             'Platesfaults', 'SWD', 'vertebra-column', 'winequality-red', 'hayes-roth']

CLASSIFIERS_NAME = ['NB', 'KNN', 'MLP']

METRICS = ['AvAcc', 'CBA', 'fbm']

# Number of cross-validation repetitions.
N_TIMES = 10
# Number of cross-validation folds.
FOLD = 2

# Method name.
OUR_METHOD_NAME='MC-FWMO'


# membership degree M
M = 2

# Number of K1 neighbors.
K1 = 5

# outlier factor 1/3
COEF = 1

# gbell function
a = 1
r = 1
delta = 6

# clean energy hayes-roth = 5  balance = 5 dermatology =
# newthyroid : 0.5 < 1.0 < 10
ENERGY = 0.0
