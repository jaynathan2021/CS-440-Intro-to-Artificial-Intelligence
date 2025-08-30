# naive_bayes.py
# ---------------
# Licensing Information:  You are free to use or extend this projects for
# educational purposes provided that (1) you do not distribute or publish
# solutions, (2) you retain this notice, and (3) you provide clear
# attribution to the University of Illinois at Urbana-Champaign
#
# Created by Justin Lizama (jlizama2@illinois.edu) on 09/28/2018
# Last Modified 8/23/2023


"""
This is the main code for this MP.
You only need (and should) modify code within this file.
Original staff versions of all other files will be used by the autograder
so be careful to not modify anything else.
"""


import reader
import math
from tqdm import tqdm
from collections import Counter


'''
util for printing values
'''
def print_values(laplace, pos_prior):
    print(f"Unigram Laplace: {laplace}")
    print(f"Positive prior: {pos_prior}")

"""
load_data loads the input data by calling the provided utility.
You can adjust default values for stemming and lowercase, when we haven't passed in specific values,
to potentially improve performance.
"""
def load_data(trainingdir, testdir, stemming=False, lowercase=False, silently=False):
    print(f"Stemming: {stemming}")
    print(f"Lowercase: {lowercase}")
    train_set, train_labels, dev_set, dev_labels = reader.load_dataset(trainingdir,testdir,stemming,lowercase,silently)
    return train_set, train_labels, dev_set, dev_labels


"""
Main function for training and predicting with naive bayes.
    You can modify the default values for the Laplace smoothing parameter and the prior for the positive label.
    Notice that we may pass in specific values for these parameters during our testing.
"""
def naiveBayes(dev_set, train_set, train_labels, laplace=0.1, pos_prior=0.5, silently=False):
    #train:
    # total & distinct wordcounts for pos and neg samples from training set
    pc = 0
    nc = 0
    v = 0         

    # dictionaries for wordcounts for pos & neg samples
    wcp = {}
    wcn = {}     
    
    #train:
    counter = 0 # absolute brain damage but I have been coding for 50 hrs
    for sample in train_set:
        label = train_labels[counter]
        for word in sample:
            if word not in wcn and word not in wcp:
                v += 1

            if word not in wcn:
                wcn[word] = 0
            if word not in wcp:
                wcp[word] = 0

            # update word count by label
            if label == 1:
                wcp[word] += 1
                pc += 1
            else:
                wcn[word] += 1
                nc += 1

        counter += 1

    #dev:
    yhats = []
    
    for doc in tqdm(dev_set, disable=silently):
        logp = math.log(pos_prior)
        logn = math.log(1-pos_prior)
        
        #smoothing for pos and neg
        for word in doc:
            if word not in wcp:
                logp += math.log( laplace / (pc + laplace * (1 + v)) ) 
            if word not in wcn: 
                logn += math.log( laplace / (nc + laplace * (1 + v)) )  
            if word in wcp:
                logp += math.log( (wcp[word] + laplace) / (pc + laplace*(v + 1)) )
            if word in wcn: 
                logn += math.log( (wcn[word] + laplace) / (nc + laplace*(v + 1)) )

        if logp > logn:
            yhats.append(1)
        else:
            yhats.append(0)    
    
    return yhats