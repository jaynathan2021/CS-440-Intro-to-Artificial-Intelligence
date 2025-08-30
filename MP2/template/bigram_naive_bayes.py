# bigram_naive_bayes.py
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
utils for printing values
'''
def print_values(laplace, pos_prior):
    print(f"Unigram Laplace: {laplace}")
    print(f"Positive prior: {pos_prior}")

def print_values_bigram(unigram_laplace, bigram_laplace, bigram_lambda, pos_prior):
    print(f"Unigram Laplace: {unigram_laplace}")
    print(f"Bigram Laplace: {bigram_laplace}")
    print(f"Bigram Lambda: {bigram_lambda}")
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
Main function for training and predicting with the bigram mixture model.
    You can modify the default values for the Laplace smoothing parameters, model-mixture lambda parameter, and the prior for the positive label.
    Notice that we may pass in specific values for these parameters during our testing.
"""
def bigramBayes(dev_set, train_set, train_labels, unigram_laplace=1.0, bigram_laplace=1.0, bigram_lambda=0.2, pos_prior=0.7, silently=False):
    print_values_bigram(unigram_laplace,bigram_laplace,bigram_lambda,pos_prior)

    ngram_pos, ngram_neg = naiveBayes(dev_set, train_set, train_labels, unigram_laplace, pos_prior)
    
    bigram_pos, bigram_neg = bigramfinder(dev_set, train_set, train_labels, bigram_laplace, pos_prior)
    
    # go through each pos/neg list and update
    ngram_pos = [prob * (1 - bigram_lambda) for prob in ngram_pos]
    ngram_neg =  [prob * (1 - bigram_lambda) for prob in ngram_neg]
    bigram_pos = [prob * bigram_lambda for prob in bigram_pos]
    bigram_neg = [prob * bigram_lambda for prob in bigram_neg]


    yhats = []
    for i in range(len(ngram_pos)): 
        if ngram_pos[i] + bigram_pos[i] >= ngram_neg[i] + bigram_neg[i]:
            yhats.append(1)
        else:
            yhats.append(0)
    
    return yhats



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
    p_pos_given_words = []
    p_neg_given_words = []
    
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

        p_pos_given_words.append(logp)
        p_neg_given_words.append(logn)
    
    return p_pos_given_words, p_neg_given_words


def bigramfinder(dev_set, train_set, train_labels, laplace=0.1, pos_prior=0.5, silently=False):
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
        for i in range(0, len(sample)-1, 2):
            word1 = sample[i]
            word2 = sample[i+1]
            word = word1 + word2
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
    p_pos_given_words = []
    p_neg_given_words = []
    
    for doc in dev_set:
        logp = math.log(pos_prior)
        logn = math.log(1-pos_prior)
        
        #smoothing for pos and neg
        for i in range(0, len(doc)-1, 2):
            word1 = doc[i]
            word2 = doc[i+1]
            word = word1 + word2
            if word not in wcp:
                logp += math.log( laplace / (pc + laplace * (1 + v)) ) 
            if word not in wcn: 
                logn += math.log( laplace / (nc + laplace * (1 + v)) )  
            if word in wcp:
                logp += math.log( (wcp[word] + laplace) / (pc + laplace*(v + 1)) )
            if word in wcn: 
                logn += math.log( (wcn[word] + laplace) / (nc + laplace*(v + 1)) )

        p_pos_given_words.append(logp)
        p_neg_given_words.append(logn)
    
    return p_pos_given_words, p_neg_given_words