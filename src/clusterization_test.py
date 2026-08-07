"""
This document contains the code relative to Sections 3.2.2, 3.2.3, 3.2.4 and 3.3 of the article: G. Tapia and A. Colome, "Gesture Segmentation and Recognition of Robotic Trajectories"
"""

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from sklearn.mixture import GaussianMixture
import pandas as pd

from functions import *

# Printing options setting
np.set_printoptions(suppress=True, precision=4)
np.set_printoptions(linewidth=np.inf)


def main_clusterization_test(folder_name_="",filename_="", show=""):
    """
    Executes clustering, similarity analysis, dictionary definition and recognition for robotic trajectory gestures.

    Parameters:
    - folder_name_ (str): Path to the directory containing data files. If not provided, it defaults to command line arguments.
    - filename_ (str): Name of the file to be processed. If not provided, it defaults to command line arguments.
    - show (bool): If True, displays plots. Default is False.

    Returns:
    - key_estimated_word (str): The key of the estimated word (gesture) from the dictionary.

    This function loads params ('Matrix_Params.csv') and label ('Matrix_Labels.csv') matrices. It performs Gaussian Mixture Model (GMM)
    clustering of the sub-gestures based on the paramters, computes cluster-to-cluster or point-to-cluster similarity, defines Reference
    dictionary and classificates the gesture to the most similar gesture on dictionary using personalized Levenshtein distance.

    Notes:
    Loading:
    -  Matrix_Names.csv (CSV): labels of each sub-gesture (Matrix_Params.csv row)
    -  Matrix_Params.csv (CSV): matrix with parameters of each sub-gesture

    """

    # # CKECK REDUNDANCY OF VARIABLES (DOES NOT AFFECT TO CODE)
    # Matrix_Params=get_matrix_all(rel_path="../data/",filename='Matrix_Params.csv',delimiter=",")
    # Matrix_Params=Matrix_Params[:,2:] # removing translation variable
    # Correlation_Matrix_Params = np.corrcoef(Matrix_Params, rowvar=False)
    # print(Correlation_Matrix_Params)
    # input()

    # 3.2.2 GMMs CLUSTERING ------------------------------------------------------------------------------------------------------
    print('3.2.2 GMMs CLUSTERING: started')

    Matrix_Clustering, clusters, gmm1, dictionary_list_array, effectiveness_mean =get_clustering(num_clusters=5,filename_Params='Matrix_Params.csv',
    filename_labels='Matrix_Names.csv',return_all=True, grouping='yes_but_not_print',show=False)
    # Matrix_Clustering, clusters, gmm1, dictionary_list_array, effectiveness_mean =get_clustering(num_clusters=5,filename_Params='Matrix_Params.csv',
    # filename_labels='Matrix_Names.csv',return_all=True, grouping=True,show=False)
    # Matrix_Clustering, clusters, gmm1 =get_clustering(num_clusters=6,filename_Params='Matrix_Params (copy).csv',filename_labels='Matrix_Labels (copy).csv',return_all=True, grouping=True,show=False)
    # Matrix_Clustering, clusters, gmm1, dictionary_list_array =get_clustering(num_clusters=6,filename_Params='Matrix_Params.csv',filename_labels='Matrix_Labels.csv',return_all=True, grouping=True,show=False)
    # Matrix_Clustering, clusters, gmm1, dictionary_list_array, effectiveness_mean =get_clustering(num_clusters=6,filename_Params='Matrix_Params.csv',filename_labels='Matrix_Labels.csv',return_all=True, grouping=True,show=False,remove_strings=['M4','M6','K6','K10','A9','A4','A7','A6'])

    # SIM_MATRIX CREATION FROM MODEL
    columns=['clu']+clusters.tolist()
    Sim_Matrix_From_Model = pd.DataFrame(data=Matrix_Clustering[:,2:], index=Matrix_Clustering[:,0], columns=columns)

    print('3.2.2 GMMs CLUSTERING: finished\n-')

    # 3.2.4 CLUSTER-TO-CLUSTER SIMILARITY ------------------------------------------------------------------------------------------------------
    Cluster_to_Cluster_Sim=True

    if Cluster_to_Cluster_Sim:
        print('3.2.4 CLUSTER-TO-CLUSTER SIMILARITY: started')

        # KULLBACK–LEIBLER (KL) DIVERGENCE APPROACH
        covariances=gmm1.covariances_
        means=gmm1.means_
        kl_divergences_orig=compute_kl_divergence_all_clusters(covariances, means, normalize=False)

        # NORMALIZATION OF THE KL DIVERGENCE MATRIX - AUTOMATIC SET WITH A GOAL ON DIAGONAL MEAN
        # INPUTS
        goal_diagonal_mean=0.7
        # goal_diagonal_mean=effectiveness_mean

        # INITIALIZATION
        diagonal_mean_old=0
        diagonal_mean=0
        interval_alpha=0.01

        diagonal_distance_old=np.inf
        diagonal_distance=diagonal_distance_old

        kl_divergences=None
        prob_kl_divergences=None

        # ITERATIVE APPROACH
        print('Cluster-to-cluster similarity iterative approach has started...')
        for alpha in np.arange(10, 1000, interval_alpha):
            if diagonal_distance<=diagonal_distance_old:
                diagonal_mean_old=np.copy(diagonal_mean)
                diagonal_distance_old=np.copy(diagonal_distance)
                kl_divergences=kl_divergences_orig/alpha
                prob_kl_divergences=distance_to_probability(kl_divergences)
                diagonal_mean=np.mean(np.diag(prob_kl_divergences))
                diagonal_distance=np.abs(goal_diagonal_mean-diagonal_mean)
            else:
                alpha=alpha-interval_alpha
                print('ALPHA FOUND: ',alpha)
                break

        # DEFINITION OF POINT-TO-CLUSTER SIMILARITY MATRIX
        Sim_Matrix_ClustertoCluster=pd.DataFrame(data=prob_kl_divergences, index=clusters, columns=clusters)

        print('Sim_Matrix_ClustertoCluster \n',Sim_Matrix_ClustertoCluster)

        print('3.2.4 CLUSTER-TO-CLUSTER SIMILARITY: finished\n-')
    else:
        pass
    # 3.2.5 POINT-TO-CLUSTER SIMILARITY ------------------------------------------------------------------------------------------------------
    print('3.2.5 POINT-TO-CLUSTER SIMILARITY: started')
    Point_to_Cluster_Sim=True

    already_computed_from_model=False
    # IF ALREADY COMPUTED ON MODEL
    if already_computed_from_model:
        Sim_Matrix_All=Sim_Matrix_From_Model
    else:
        # IF NOT COMPUTED YET, PROBABILITIES ARE COMPUTED DIRECTLY FROM GMM1 MODEL
        Matrix_Clustering_Predicted, clusters_pred =get_clustering(filename_Params='Matrix_Params.csv',filename_labels='Matrix_Names.csv',
        gmm=gmm1, return_clusters=True, grouping='yes_but_not_print')
        columns_pred=['clu']+clusters_pred.tolist()
        Sim_Matrix_All= pd.DataFrame(data=Matrix_Clustering_Predicted[:,2:], index=Matrix_Clustering_Predicted[:,0], columns=columns_pred)

    print('Sim_Matrix_All \n',Sim_Matrix_All)

    print('3.2.5 POINT-TO-CLUSTER SIMILARITY: finished\n-')

    # 3.3 SURGEME RECOGNIITION ------------------------------------------------------------------------------------------------------
    # 3.3.1 SURGEME VOCABULARY AND DICTIONARY DEFINITION ------------------------------------------------------------------------------------------------------
    print('3.3.1 SURGEME VOCABULARY AND DICTIONARY DEFINITION: started')

    # DEFINE GESTURES (WORDS) DICTIONARY
    dictionary=group_by_first_letter(dictionary_list_array) # Concatenate clusters to form words by grouping by gestures
    print('DICTIONARY: ',dictionary)
    dictionary_list=list(dictionary.values())

    print('3.3.1 SURGEME VOCABULARY AND DICTIONARY DEFINITION: finished\n-')

    # 3.3.2 SURGEME CLASSIFICATION ------------------------------------------------------------------------------------------------------
    print('3.3.2 SURGEME CLASSIFICATION: started')

    # SELECT TRAJECTORY (SURGEME) BY SELECTING ROWS WHERE THE INDEX STARTS WITH LABEL 'XXXXX'
    Matrix_Sim = Sim_Matrix_All[Sim_Matrix_All.index.str.startswith('24-01-17_A001S')]
    input_seq=Matrix_Sim[:]['clu'].tolist()

    # CLASSIFCATION ESTIMATION TO A WORD FROM DICTIONARY
    input_sequence = input_seq
    dictionary_list = dictionary_list

    if Cluster_to_Cluster_Sim:
        print('\nSimilarity Type: Cluster_to_Cluster_Sim')
        estimated_word = estimate_word(input_sequence, dictionary_list, prob_matrix=Sim_Matrix_ClustertoCluster, labels=None, return_changes=True)
        key_estimated_word=find_key_by_value(dictionary,estimated_word)
        print(f"Estimated key: {key_estimated_word} \nEstimated Word (Value):{estimated_word}")
    else:
        pass
    if Cluster_to_Cluster_Sim:
        print('\nSimilarity Type: Point_to_Cluster_Sim')
        estimated_word = estimate_word(input_sequence, dictionary_list, prob_matrix=Matrix_Sim, labels=Matrix_Sim.index.tolist(), return_changes=True)
        key_estimated_word=find_key_by_value(dictionary,estimated_word)
        print(f"Estimated key: {key_estimated_word} \nEstimated Word (Value):{estimated_word}")
    else:
        pass

    print('\n3.3.2 SURGEME CLASSIFICATION: finished\n-')

    plt.show()

    return key_estimated_word

if __name__ == "__main__":
    main_clusterization_test()
