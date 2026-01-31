"""Dummy classification system.

Dummy solution the COM2004/3004 assignment.

REWRITE THE FUNCTIONS BELOW AND REWRITE THIS DOCSTRING

version: v1.0
"""

from typing import List

import numpy as np
from utils import utils
from utils.utils import Puzzle

# My Imports
import scipy.linalg
import matplotlib.pyplot as plt
import matplotlib.cm as cm

# The required maximum number of dimensions for the feature vectors.
N_DIMENSIONS = 20

# My Public Variables
type_int = 0
high_Features = []
low_Features = []

def load_puzzle_feature_vectors(image_dir: str, puzzles: List[Puzzle]) -> np.ndarray:
    """Extract raw feature vectors for each puzzle from images in the image_dir.

    The raw feature vectors are just the pixel values of the images stored
    as vectors row by row. The code does a little bit of work to center the
    image region on the character and crop it to remove some of the background.

    You are free to replace this function with your own implementation but
    the implementation being called from utils.py should work fine. Look at
    the code in utils.py if you are interested to see how it works. Note, this
    will return feature vectors with more than 20 dimensions so you will
    still need to implement a suitable feature reduction method.

    Args:
        image_dir (str): Name of the directory where the puzzle images are stored.
        puzzle (dict): Puzzle metadata providing name and size of each puzzle.

    Returns:
        np.ndarray: The raw data matrix, i.e. rows of feature vectors.

    """
    return utils.load_puzzle_feature_vectors(image_dir, puzzles)


def reduce_dimensions(data: np.ndarray, model: dict) -> np.ndarray:
    """

    This function uses PCA to reduce the initial 400 features to 50. These 50 features are then used in a
    version of forward selection which uses divergence and multi-divergence to attain the best scores. This
    is achieved using a while loop which repeats untill 20 features are selected. Within this while loop:

    First, each features top 3 total divergence for each char (26) is compared to the highest variance of the
    selected features (starts as just 0). If there are no matching divergence the that feature is added. If
    there are matching divergence, their compared to see if more than two of the three highest are higher than
    that of the features within the selected. If they are they are swapped out.

    second, If the list of selected features is >= 8 and also divisible by 4. The multidivergence for
    each combination of quarters of the selected feature list is compared and the quarter with the lowest is
    swapped out by one of a selection of generated features of matching size that arnt within the selected
    features. This selection is compared one by one by multidivergence with the other quarters which remain
    and the one with highest multi-divergence is put into the selected features in place of the lowest quarter.

    Third, If the list of selected features is >= 4 and also divisible by 2. The multidivergence for each half is
    Calculated. If the multidivergence is below a threshold the half with the lowest combined total divergence is
    replaced. This is achieved by comparing the remaining half with a selection of generated features of matching
    size (which arnt in the selected features). The generated features with the highest multi-divergence are then
    swapped out with the half being removed.

    Finally,
    if the while loop keeps generating the same list of features which is below 20. The next feature, not within the
    selected features, with the highest total divergence is added to the selected features list.

    Args:
        data (np.ndarray): The feature vectors to reduce.
        model (dict): A dictionary storing the model data that may be needed.

    Returns:
        np.ndarray: The reduced feature vectors.
    """

    print("Original Data:",data.shape)
    covarianceMatrix = np.cov(data, rowvar=0) ## PCA calculation Steps
    cmRows = covarianceMatrix.shape[0]

    eigenValue_pca, eigenVector_pca = scipy.linalg.eigh(covarianceMatrix, eigvals=(cmRows - 50, cmRows - 1))
    eigenVector_pca = np.fliplr(eigenVector_pca)

    pca_data = np.dot((data - np.mean(data)), eigenVector_pca) ## PCA'd data

    print("pca_data:",pca_data.shape)

    global type_int ## Int used to tell if current calc is for high or low res

    ## Find some way of saving the type to the model so I can used calculated training features on test
    if (len(pca_data[:,0])) < 1560 and (type_int % 2) == 0:
        type_int = type_int + 1
        features = model["features"]
        print("High Res Features: ", features)
        return pca_data[:,features]

    if (len(pca_data[:,0])) < 1560 and (type_int % 2) != 0:
        features = model["features"]
        print("Low Res Features: ", features)
        return pca_data[:,features]

    if (type_int % 2) == 0:
        divChangeValue = 200 ##Value of muilti divergence acceptable for high rez
    else:
        divChangeValue = 1200 ##Value of muilti divergence acceptable for low rez
    
    type_int = type_int + 1

    ## Split training data by letters, calculate divergences using classes of each letter and the 50 features
    ## take features that give highest total variance for each letter (divergence should have shape of (50,) take highest of that)
    ## or use some version of code below using variance bettween letters rather than features
    ## then use same features for the testing process rather than recalculating features.
    labels = model["labels_train"]
    labels = np.array(labels)

    alocations = np.where(labels=='A')[0].tolist() ## Getting locations of data representing each letter
    blocations = np.where(labels=='B')[0].tolist()
    clocations = np.where(labels=='C')[0].tolist()
    dlocations = np.where(labels=='D')[0].tolist()
    elocations = np.where(labels=='E')[0].tolist()
    flocations = np.where(labels=='F')[0].tolist()
    glocations = np.where(labels=='G')[0].tolist()
    hlocations = np.where(labels=='H')[0].tolist()
    ilocations = np.where(labels=='I')[0].tolist()
    jlocations = np.where(labels=='J')[0].tolist()
    klocations = np.where(labels=='K')[0].tolist()
    llocations = np.where(labels=='L')[0].tolist()
    mlocations = np.where(labels=='M')[0].tolist()
    nlocations = np.where(labels=='N')[0].tolist()
    olocations = np.where(labels=='O')[0].tolist()
    plocations = np.where(labels=='P')[0].tolist()
    qlocations = np.where(labels=='Q')[0].tolist()
    rlocations = np.where(labels=='R')[0].tolist()
    slocations = np.where(labels=='S')[0].tolist()
    tlocations = np.where(labels=='T')[0].tolist()
    ulocations = np.where(labels=='U')[0].tolist()
    vlocations = np.where(labels=='V')[0].tolist()
    wlocations = np.where(labels=='W')[0].tolist()
    xlocations = np.where(labels=='X')[0].tolist()
    ylocations = np.where(labels=='Y')[0].tolist()
    zlocations = np.where(labels=='Z')[0].tolist()

    allLocations = [alocations, blocations, clocations, dlocations, elocations, flocations, glocations, hlocations, ilocations, jlocations, klocations, llocations, mlocations, nlocations, olocations, plocations, qlocations, rlocations, slocations, tlocations, ulocations, vlocations, wlocations, xlocations, ylocations, zlocations,]

    charDivList = []
    for char1 in range (0,26):
        charList = []
        for char2 in range (0,26):

                class1 = pca_data[allLocations[char1],:]
                class2 = pca_data[allLocations[char2],:]
                m1 = np.mean(class1, axis=0)
                m2 = np.mean(class2, axis=0)
                v1 = np.var(class1, axis=0)
                v2 = np.var(class2, axis=0)
                d12 = 0.5 * (v1 / v2 + v2 / v1 - 2) + 0.5 * (m1 - m2) * (m1 - m2) * (1.0 / v1 + 1.0 / v2)

                charList = charList + [d12]

        charDivList = charDivList + [charList] ## List of 26 chars, each list contains 25 divergences representing the divergence with each other char

    featureCharDivTotals = []
    for feature in range (0,50):
        totalsList = []

        for char1 in range (0,26):
            total = 0

            for char2 in range (0,26):
                total = total + charDivList[char1][char2][feature]

            totalsList = totalsList + [total]

        featureCharDivTotals = featureCharDivTotals + [totalsList] ## list of 50 features, containing 26 total divs for each char

    featureMaxDiv = []
    fakeFeatureDivTotals = featureCharDivTotals
    for feature in range (0,50):
        topDivs = []

        for i in range (5):

            maxIndex = np.argmax(fakeFeatureDivTotals[feature])
            fakeFeatureDivTotals[feature][maxIndex] = 0
            topDivs = topDivs + [maxIndex]

        featureMaxDiv = featureMaxDiv + [topDivs] ## List of top 5 chars with max divergences

    featureDivTotal = []
    for feature in range (0,50):
        featureDivTotal = featureDivTotal + [sum(featureCharDivTotals[feature])] ## 50 total feature divergences

    allFeatures = [0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,43,44,45,46, 47,48,49] ## list of all features

    selected = [np.argmax(featureDivTotal)] ## Selecting initial selected feature

    itNum = 0 ## Int representing itteration
    editPoint = 50 ## Variable to tell while loop to add new feature if stuck.
    while len(selected) < 20:
        itNum = itNum + 1

        if editPoint <= itNum:
            editPoint = editPoint + 10
            fakeDivTotals = featureDivTotal
            for i in range (len(fakeDivTotals)):
                maxIndex = np.argmax(fakeDivTotals)
                if maxIndex not in selected:
                    selected = selected + [maxIndex]
                    break
                else:
                    fakeDivTotals[maxIndex] = 0

        highestDivs = []
        for sf in range (len(selected)):
            total = []
            for i in range (4):
                total = total + [featureMaxDiv[sf][i]]

            highestDivs = highestDivs + [total]

        totalDivs = []
        for sf in range (len(selected)):
            for i in range (4):
                totalDivs = totalDivs + [featureMaxDiv[sf][i]]

        for feature in range (0,50):
            if feature not in selected:

                max1 = featureMaxDiv[feature][0]
                max2 = featureMaxDiv[feature][2]
                max3 = featureMaxDiv[feature][3]

                if max1 not in totalDivs and max2 not in totalDivs and max3 not in totalDivs:

                    selected = selected + [feature]
                    break

                if max1 not in totalDivs and max2 not in totalDivs or max2 not in totalDivs and max3 not in totalDivs or max3 not in totalDivs and max1 not in totalDivs:
                    selected = selected + [feature]
                    break

                for sf in range (len(selected)):
                    highDivs = np.array(highestDivs[sf])

                    max1Pos = np.where(highDivs==max1)[0].tolist()
                    max2Pos = np.where(highDivs==max2)[0].tolist()
                    max3Pos = np.where(highDivs==max3)[0].tolist()

                    sfcomp1 = featureCharDivTotals[selected[sf]][max1]
                    fcomp1 = featureCharDivTotals[feature][max1]

                    sfcomp2 = featureCharDivTotals[selected[sf]][max2]
                    fcomp2 = featureCharDivTotals[feature][max2]

                    sfcomp3 = featureCharDivTotals[selected[sf]][max3]
                    fcomp3 = featureCharDivTotals[feature][max3]

                    if (sfcomp1 < fcomp1 and sfcomp2 < fcomp2) or (sfcomp2 < fcomp2 and sfcomp3 < fcomp3) or (sfcomp1 < fcomp1 and sfcomp3 < fcomp3):
                        selected[i] = feature

        highestDivs = []
        for sf in range (len(selected)):
            total = []
            for i in range (4):
                total = total + [featureMaxDiv[sf][i]]

            highestDivs = highestDivs + [total]

        totalDivs = []
        for sf in range (len(selected)):
            for i in range (4):
                totalDivs = totalDivs + [featureMaxDiv[sf][i]]

        if (len(selected) % 4) == 0 and (len(selected)) >= 8:
            q1 = []
            q2 = []
            q3 = []
            q4 = []
            for i in range(int(len(selected)/4)):

                q1 = q1 + [selected[i]]
                q2pos = int(len(selected)/4)+i
                q2 = q2 + [selected[q2pos]]
                q3pos = int(len(selected)/2)+i
                q3 = q3 + [selected[q3pos]]
                q4pos = int((len(selected)/4) + (len(selected)/2)) + i
                q4 = q4 + [selected[q4pos]]

            quarters = [q1,q2,q3,q4]
            divergences = []

            for i in range(4):
                qDivs = []
                for j in range(4):
                    if i != j:

                        ##MultiDivergence
                        ndim = int(len(selected)/4)
                        # compute mean vectors
                        mu1 = np.mean(pca_data[:, quarters[i]], axis=0)
                        mu2 = np.mean(pca_data[:, quarters[j]], axis=0)
                         # compute distance between means
                        dmu = mu1 - mu2
                        # compute covariance and inverse covariance matrices
                        cov1 = np.cov(pca_data[:, quarters[i]], rowvar=0)
                        cov2 = np.cov(pca_data[:, quarters[j]], rowvar=0)
                        icov1 = np.linalg.inv(cov1)
                        icov2 = np.linalg.inv(cov2)
                        # plug everything into the formula for multivariate gaussian divergence
                        d12= 0.5 * np.trace(np.dot(icov1, cov2) + np.dot(icov2, cov1) - 2 * np.eye(ndim)) + 0.5 * np.dot(np.dot(dmu, icov1 + icov2), dmu)

                        qDivs = qDivs + [d12]

                divergences = divergences + [qDivs]

            sumDivergences = [sum(divergences[0]),sum(divergences[1]),sum(divergences[2]),sum(divergences[3])]

            for pos1 in range (4):
                for pos2 in range (3):
                    if divergences[pos1][pos2] < 100:
                         sumDivergences[i] = sumDivergences[i] - 10

            minIndex = np.argmin(sumDivergences)
            maxindex1 = np.argmax(sumDivergences)
            sumDivergences[maxindex1] = 0
            maxindex2 = np.argmax(sumDivergences)
            sumDivergences[maxindex2] = 0
            maxindex3 = np.argmax(sumDivergences)
            sumDivergences[maxindex3] = 0

            maxIndexs = [maxindex1,maxindex2,maxindex3]

            highest = 0
            positions = []

            possibleQuarters = []
            for i in range(0, len(allFeatures), (int(len(selected)/4))):

                if (i + (int(len(selected)/4))) > 49:
                    break

                possible = allFeatures[i:i + (int(len(selected)/4))]
                numIn = 0

                for j in range (len(possible)):

                    if possible[j] in selected:
                        numIn = numIn + 1

                if numIn == 0:
                    possibleQuarters = possibleQuarters + [possible]

            for q in range (0,3):
                for i in range (len(possibleQuarters)):

                    ndim = int(len(selected)/4)
                    # compute mean vectors
                    mu1 = np.mean(pca_data[:, quarters[maxIndexs[q]]], axis=0)
                    mu2 = np.mean(pca_data[:, possibleQuarters[i]], axis=0)
                     # compute distance between means
                    dmu = mu1 - mu2
                    # compute covariance and inverse covariance matrices
                    cov1 = np.cov(pca_data[:, quarters[maxIndexs[q]]], rowvar=0)
                    cov2 = np.cov(pca_data[:, possibleQuarters[i]], rowvar=0)
                    icov1 = np.linalg.inv(cov1)
                    icov2 = np.linalg.inv(cov2)
                    # plug everything into the formula for multivariate gaussian divergence
                    d12= 0.5 * np.trace(np.dot(icov1, cov2) + np.dot(icov2, cov1) - 2 * np.eye(ndim)) + 0.5 * np.dot(np.dot(dmu, icov1 + icov2), dmu)

                    if d12 > highest:
                        highest = d12
                        positions = possibleQuarters[i]

            for i in range (len(positions)):

                index = selected.index(quarters[minIndex][i])
                selected[index] = positions[i]


        highestDivs = []
        for sf in range (len(selected)):
            total = []
            for i in range (4):
                total = total + [featureMaxDiv[sf][i]]

            highestDivs = highestDivs + [total]

        totalDivs = []
        for sf in range (len(selected)):
            for i in range (4):
                totalDivs = totalDivs + [featureMaxDiv[sf][i]]

        if (len(selected) % 2) == 0 and (len(selected) / 2) >= 4:
            divergences = []
            halvs = [selected[:(int(len(selected) /2))],selected[(int(len(selected) /2)):]]

            ##MultiDivergence
            ndim = int(len(selected)/2)
            # compute mean vectors
            mu1 = np.mean(pca_data[:, halvs[0]], axis=0)
            mu2 = np.mean(pca_data[:, halvs[1]], axis=0)
             # compute distance between means
            dmu = mu1 - mu2
            # compute covariance and inverse covariance matrices
            cov1 = np.cov(pca_data[:, halvs[0]], rowvar=0)
            cov2 = np.cov(pca_data[:, halvs[1]], rowvar=0)
            icov1 = np.linalg.inv(cov1)
            icov2 = np.linalg.inv(cov2)
            # plug everything into the formula for multivariate gaussian divergence
            d12= 0.5 * np.trace(np.dot(icov1, cov2) + np.dot(icov2, cov1) - 2 * np.eye(ndim)) + 0.5 * np.dot(np.dot(dmu, icov1 + icov2), dmu)

            if d12 < divChangeValue:
                firstHalfSum = 0
                secondHalfSum = 0
                for sf in range (len(selected)):

                    if sf < len(selected)/2:
                        firstHalfSum = firstHalfSum + featureCharDivTotals[selected[sf]][featureMaxDiv[selected[sf]][0]] + featureCharDivTotals[selected[sf]][featureMaxDiv[selected[sf]][1]] + featureCharDivTotals[selected[sf]][featureMaxDiv[selected[sf]][2]]

                    else:
                        secondHalfSum = secondHalfSum + featureCharDivTotals[selected[sf]][featureMaxDiv[selected[sf]][0]] + featureCharDivTotals[selected[sf]][featureMaxDiv[selected[sf]][1]] + featureCharDivTotals[selected[sf]][featureMaxDiv[selected[sf]][2]]

                if firstHalfSum < secondHalfSum:
                    toCompair = halvs[0]
                    toKeep = halvs[1]
                    first = True
                else:
                    toCompair = halvs[1]
                    toKeep = halvs[0]
                    first = False

                possibleHalvs = []
                for i in range(0, len(allFeatures), (int(len(selected)/2))):

                    if (i + (int(len(selected)/4))) > 49:
                        break

                    possible = allFeatures[i:i + (int(len(selected)/2))]
                    numIn = 0

                    for j in range (len(possible)):

                        if possible[j] in selected:
                            numIn = numIn + 1

                        if numIn == 0:
                            possibleHalvs = possibleHalvs + [possible]

                positions = []
                highest = 0

                for feature in range (len(possibleHalvs)):
                    if feature not in toKeep:

                        ##MultiDivergence
                        ndim = int(len(selected)/2)
                        # compute mean vectors
                        mu1 = np.mean(pca_data[:, toKeep], axis=0)
                        mu2 = np.mean(pca_data[:, possibleHalvs[feature]], axis=0)
                         # compute distance between means
                        dmu = mu1 - mu2
                        # compute covariance and inverse covariance matrices
                        cov1 = np.cov(pca_data[:, toKeep], rowvar=0)
                        cov2 = np.cov(pca_data[:, possibleHalvs[feature]], rowvar=0)
                        icov1 = np.linalg.inv(cov1)
                        icov2 = np.linalg.inv(cov2)
                        # plug everything into the formula for multivariate gaussian divergence
                        d12= 0.5 * np.trace(np.dot(icov1, cov2) + np.dot(icov2, cov1) - 2 * np.eye(ndim)) + 0.5 * np.dot(np.dot(dmu, icov1 + icov2), dmu)

                    if d12 > highest:
                        highest = d12
                        positions = possibleHalvs[feature]

                if first:
                    for i in range(len(halvs[0])):
                        selected[i] = positions[i]
                else:
                    for i in range(len(halvs[0])):
                        selected[(int(len(selected)/2))+i] = positions[i]

        if len(selected) >= 20 or itNum > 2500:
            selected = selected[:20]
            break

    toSave = np.array(selected)
    toSave = toSave.tolist() ## convering list to list of ints from int64

    print("Features: ",toSave) ## Printing selected features

    model["features"] = toSave ## saving features to the model

    return pca_data[:,selected] ## returning the PCA data with only the selected features


def process_training_data(fvectors_train: np.ndarray, labels_train: np.ndarray) -> dict:
    """
    This function creates a model containing the labels of the training data, the features calculated by the reduce dimensions
    function during the training fase, and the reduced feature vectors them selves to use witin the classify squares function.

    Args:
        fvectors_train (np.ndarray): training data feature vectors stored as rows.
        labels_train (np.ndarray): the labels corresponding to the feature vectors.

    Returns:
        dict: a dictionary storing the model data.
    """

    model = {}
    model["labels_train"] = labels_train.tolist()
    model["features"] = []
    fvectors_train_reduced = reduce_dimensions(fvectors_train, model)
    model["fvectors_train"] = fvectors_train_reduced.tolist()
    return model

def classify_squares(fvectors_test: np.ndarray, model: dict) -> List[str]:
    """
    This classifier uses the nearest nabour technique to label each image with its expected character. The code for the nearest
    nabour program was taken from a lab studied previously during this semester and edited to accomadate the current data set and inputs.

    Args:
        fvectors_train (np.ndarray): feature vectors that are to be classified, stored as rows.
        model (dict): a dictionary storing all the model parameters needed by your classifier.

    Returns:
        List[str]: A list of classifier labels, i.e. one label per input feature vector.
    """

    ##Nearest Nabour Classifier
    labels_train = model["labels_train"]
    train_labels = np.array(labels_train)
    fvectors_train = model["fvectors_train"]
    train_data = np.array(fvectors_train)

    x = np.dot(fvectors_test, train_data.transpose())
    modtest = np.sqrt(np.sum(fvectors_test * fvectors_test, axis=1))
    modtrain = np.sqrt(np.sum(train_data * train_data, axis=1))
    dist = x / np.outer(modtest, modtrain.transpose())

    nearest = np.argmax(dist, axis=1)
    mdist = np.max(dist, axis=1)
    label = train_labels[nearest]

    return label


def find_words(labels: np.ndarray, words: List[str], model: dict) -> List[tuple]:
    """
    This function iterates through the labels (The classified wordsearch) column by column, row by row checking each possible
    location the word could be in both the horisonal, verital, diagonal to the left, and diagonal to the right directions at each
    (row,col). Before a the adjasent letters are checked, the algorithm makes sure the length of the word isnt greater than the
    remaining cols or rows in that direction. The algorithm also stops searching for the word if the word has been found already. This
    is achieved by calculating the percentage of correctness for each possible location by checking each letter along the word length
    with the corrasponding letter in the word being searched for. Once all words are checked for it returns the highest likely positions.

    Args:
        labels (np.ndarray): 2-D array storing the character in each
            square of the wordsearch puzzle.
        words (list[str]): A list of words to find in the wordsearch puzzle.
        model (dict): The model parameters learned during training.

    Returns:
        list[tuple]: A list of four-element tuples indicating the word positions.
    """

    calcPositions = []
    numOfWords = len(words)
    numOfRow = len(labels)
    numOfCol = len(labels[0])
    ##print("Num of Words: ",numOfWords)
    ##print("Num of Row: ",numOfRow)
    ##print("Num of Column: ",numOfCol)

    for i in range (len(words)):
        currentWord = words[i].upper()
        lengthWord = len(currentWord)
        currentMax = 0
        currentPosition = ()

        for row in range(numOfRow):
            for col in range(numOfCol):
                if (numOfCol - col) >= lengthWord and currentMax < 100: ## Ensures word being searched for fits in remaining rows and columns
                    percentRight, isForward = checkRight(currentWord,labels,col,row) ## Calculates percentage right
                    if percentRight > currentMax:
                        currentMax = percentRight ## sets new highest percentage
                        if isForward: # Checks if word forwards or backwards
                            currentPosition = (row,col,row,(col+lengthWord-1)) # (start_row, start_col, end_row, end_col)
                        else:
                            currentPosition = (row,(col+lengthWord-1),row,col)

                if (numOfRow - row) >= lengthWord and currentMax < 100:
                    percentRight, isForward = checkDown(currentWord,labels,col,row)
                    if percentRight > currentMax:
                        currentMax = percentRight
                        if isForward: # (start_row, start_col, end_row, end_col)
                            currentPosition = (row,col,(row+lengthWord-1),col)
                        else:
                            currentPosition = ((row+lengthWord-1),col,row,col)

                if (numOfRow - row) >= lengthWord and (numOfCol - col) >= lengthWord and currentMax < 100:
                    percentRight, isForward = checkDiagonalRight(currentWord,labels,col,row)
                    if percentRight > currentMax:
                        currentMax = percentRight
                        if isForward: # (start_row, start_col, end_row, end_col)
                            currentPosition = (row,col,(row+lengthWord-1),(col+lengthWord-1))
                        else:
                            currentPosition = ((row+lengthWord-1),(col+lengthWord-1),row,col)

                if (numOfRow - row) >= lengthWord and (col+1) >= lengthWord and currentMax < 100:
                    percentRight, isForward = checkDiagonalLeft(currentWord,labels,col,row)
                    if percentRight > currentMax:
                        currentMax = percentRight
                        if isForward: # (start_row, start_col, end_row, end_col)
                            currentPosition = (row,col,(row-(lengthWord-1)),(col-(lengthWord-1)))
                        else:
                            currentPosition = ((row-(lengthWord-1)),(col-(lengthWord-1)),row,col)

                if currentMax == 100: ## Exits search for this word if word already found.
                    break

            if currentMax == 100:
                    break

        calcPositions = calcPositions + [currentPosition] ## Saves highest likely position to positions list

    return calcPositions ## returns all positions

def checkRight(currentWord,labels,col,row):
    """
    This function calculates the percentage of the selected letters that match the current word being searched for in the word
    search in a horisontal direction from the current (row,col) position.

    Args:
        Currentword: a list of char representing the word being searched for
        labels: All the labels for the wordsearch
        col: Current column
        row: Current row
    Returns:
        Float: The percentage of the letters that match the current word
        Bool: Whether the word faces forward or backward(bool)"""

    currentRow = labels[row]
    foundword = []

    for i in range(len(currentWord)): ## Finds letters in words length in labels
        foundword = foundword + [currentRow[col+i]]

    foundRight = 0

    for i in range(len(currentWord)): ## Compairs letters in word length to letters in word
        if currentWord[i] == foundword[i]:
            foundRight = foundRight + 1

    percentRight = (foundRight / len(currentWord)) * 100 ## calculates the percentage of letters that are correct
    foundRight = 0

    for i in range((len(currentWord)-1),-1,-1): ## checks the same letters in word length backwards
        if currentWord[i] == foundword[i]:
            foundRight = foundRight + 1

    if ((foundRight / len(currentWord)) * 100) > percentRight: ## Returns backwards percentage if backwards higher correct
        percentRight = ((foundRight / len(currentWord)) * 100)
        return percentRight, False
    else:
        return percentRight, True

def checkDown(currentWord,labels,col,row):
    """
    This function calculates the percentage of the selected letters that match the current word being searched for in the word
    search in a vertical direction from the current (row,col) position.

    Args:
        Currentword: a list of char representing the word being searched for
        labels: All the labels for the wordsearch
        col: Current column
        row: Current row
    Returns:
        Float: The percentage of the letters that match the current word
        Bool: Whether the word faces forward or backward(bool)"""

    foundword = []

    for i in range (len(currentWord)):
        foundword = foundword + [labels[row+i][col]]

    foundRight = 0

    for i in range(len(currentWord)):
        if currentWord[i] == foundword[i]:
            foundRight = foundRight + 1

    percentRight = (foundRight / len(currentWord)) * 100
    foundRight = 0

    for i in range((len(currentWord)-1),-1,-1):
        if currentWord[i] == foundword[i]:
            foundRight = foundRight + 1

    if ((foundRight / len(currentWord)) * 100) > percentRight:
        percentRight = ((foundRight / len(currentWord)) * 100)
        return percentRight, False
    else:
        return percentRight, True

def checkDiagonalRight(currentWord,labels,col,row):
    """
    This function calculates the percentage of the selected letters that match the current word being searched for in the word
    search in a diagonal direction right from the current (row,col) position.

    Args:
        Currentword: a list of char representing the word being searched for
        labels: All the labels for the wordsearch
        col: Current column
        row: Current row
    Returns:
        Float: The percentage of the letters that match the current word
        Bool: Whether the word faces forward or backward(bool)"""

    foundword = []

    for i in range (len(currentWord)):
        foundword = foundword + [labels[row+i][col+i]]

    foundRight = 0

    for i in range(len(currentWord)):
        if currentWord[i] == foundword[i]:
            foundRight = foundRight + 1

    percentRight = (foundRight / len(currentWord)) * 100
    foundRight = 0

    for i in range((len(currentWord)-1),-1,-1):
        if currentWord[i] == foundword[i]:
            foundRight = foundRight + 1

    if ((foundRight / len(currentWord)) * 100) > percentRight:
        percentRight = ((foundRight / len(currentWord)) * 100)
        return percentRight, False
    else:
        return percentRight, True

def checkDiagonalLeft(currentWord,labels,col,row):
    """
    This function calculates the percentage of the selected letters that match the current word being searched for in the word
    search in a diagonal direction left from the current (row,col) position.

    Args:
        Currentword: a list of char representing the word being searched for
        labels: All the labels for the wordsearch
        col: Current column
        row: Current row
    Returns:
        Float: The percentage of the letters that match the current word
        Bool: Whether the word faces forward or backward(bool)"""

    foundword = []

    for i in range (len(currentWord)):
        foundword = foundword + [labels[row+i][col-i]]

    foundRight = 0

    for i in range(len(currentWord)):
        if currentWord[i] == foundword[i]:
            foundRight = foundRight + 1

    percentRight = (foundRight / len(currentWord)) * 100
    foundRight = 0

    for i in range((len(currentWord)-1),-1,-1):
        if currentWord[i] == foundword[i]:
            foundRight = foundRight + 1

    if ((foundRight / len(currentWord)) * 100) > percentRight:
        percentRight = ((foundRight / len(currentWord)) * 100)
        return percentRight, False
    else:
        return percentRight, True

