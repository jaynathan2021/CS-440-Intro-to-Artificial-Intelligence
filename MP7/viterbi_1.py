"""
Part 2: This is the simplest version of viterbi that doesn't do anything special for unseen words
but it should do better than the baseline at words with multiple tags (because now you're using context
to predict the tag).
"""

import math
from collections import defaultdict, Counter
from math import log

# Note: remember to use these two elements when you find a probability is 0 in the training data.
epsilon_for_pt = 1e-5
emit_epsilon = 1e-5   # exact setting seems to have little or no effect

def training(sentences):
    """
    Computes initial tags, emission words and transition tag-to-tag probabilities
    :param sentences:
    :return: intitial tag probs, emission words given tag probs, transition of tags to tags probs
    """
    init_prob = defaultdict(lambda: 0) # {init tag: #}
    emit_prob = defaultdict(lambda: defaultdict(lambda: 0)) # {tag: {word: # }}
    trans_prob = defaultdict(lambda: defaultdict(lambda: 0)) # {tag0:{tag1: # }}
    
    # TODO: (I)
    # Input the training set, output the formatted probabilities according to data statistics.
    
    tag_counter = 0

    for sent in sentences:
        prev_tag = None
        for (word, sel_tag), (next_word, next_sel_tag) in zip(sent, sent[1:] + [(None, None)]):
            if prev_tag is None:
                init_prob[sel_tag] += 1
                tag_counter += 1
            else:
                trans_prob[prev_tag][sel_tag] += 1
            
            emit_prob[sel_tag][word] += 1
            prev_tag = sel_tag

    init_prob = {sel_tag: value / tag_counter for sel_tag, value in init_prob.items()}


    # turn emission count into prob w/ formula: P(W=w|T=t) = tag with word count / total occurs of tag t 
    for sel_tag, word_counts in emit_prob.items():
        total_count = sum(word_counts.values())
        unique_word_count = len(word_counts)

        denominator = total_count + emit_epsilon * (unique_word_count + 1)

        for word, count in word_counts.items():
            emit_prob[sel_tag][word] = (count + emit_epsilon) / denominator

        emit_prob[sel_tag]["UNKOWN"] = emit_epsilon / denominator

    # turn tag brigram count into transition prob w/ formula: P(T_i+1|T_i=t1) = times tag t1 has t2 trailin it / total occurs of tag t1 
    for tag2, tag1 in trans_prob.items():
        total_count = sum(tag1.values())
        unique_count = len(tag1)
        
        denominator = total_count + emit_epsilon * (unique_count + 1)
        trans_prob[tag2] = {cur_tag: (tag1[cur_tag] + emit_epsilon) / denominator for cur_tag in tag1}


    return init_prob, emit_prob, trans_prob

def viterbi_stepforward(i, word, prev_prob, prev_predict_tag_seq, emit_prob, trans_prob):
    """
    Does one step of the viterbi function
    :param i: The i'th column of the lattice/MDP (0-indexing)
    :param word: The i'th observed word
    :param prev_prob: A dictionary of tags to probs representing the max probability of getting to each tag at in the
    previous column of the lattice
    :param prev_predict_tag_seq: A dictionary representing the predicted tag sequences leading up to the previous column
    of the lattice for each tag in the previous column
    :param emit_prob: Emission probabilities
    :param trans_prob: Transition probabilities
    :return: Current best log probs leading to the i'th column for each tag, and the respective predicted tag sequences
    """
    log_prob = {} # This should store the log_prob for all the tags at current column (i)
    predict_tag_seq = {} # This should store the tag sequence to reach each tag at column (i)

    # TODO: (II)
    # implement one step of trellis computation at column (i)
    # You should pay attention to the i=0 special case.

    # base case at i=0
    tag_sets = list(emit_prob.keys())

    if not i:
        emit_prob_sets = [emit_prob[sel_tag].get(word, log(emit_epsilon)) for sel_tag in tag_sets]
        log_prob = dict(zip(tag_sets, emit_prob_sets))
        predict_tag_seq = {sel_tag: [sel_tag] for sel_tag in tag_sets}
        return log_prob, predict_tag_seq
    
    for sel_tag in tag_sets:
        set_max = float('-inf')
        saved_tag = None

        em_prob_key = word if word in emit_prob[sel_tag] else "UNKOWN"
        em_prob_default = log(emit_epsilon) if em_prob_key == "UNKOWN" else emit_prob[sel_tag][word]
        
        for prev_tag in prev_prob:
            trans_prob_val = log(trans_prob[prev_tag].get(sel_tag, emit_epsilon))
            saved_emmit = log(emit_prob[sel_tag].get(em_prob_key, em_prob_default))
            prob = prev_prob[prev_tag] + trans_prob_val + saved_emmit
            set_max, saved_tag = max((set_max, saved_tag), (prob, prev_tag))
            
        log_prob[sel_tag] = set_max
        predict_tag_seq[sel_tag] = prev_predict_tag_seq.get(saved_tag, []) + [sel_tag]
        
    return log_prob, predict_tag_seq

def viterbi_1(train, test, get_probs=training):
    '''
    input:  training data (list of sentences, with tags on the words). E.g.,  [[(word1, tag1), (word2, tag2)], [(word3, tag3), (word4, tag4)]]
            test data (list of sentences, no tags on the words). E.g.,  [[word1, word2], [word3, word4]]
    output: list of sentences, each sentence is a list of (word,tag) pairs.
            E.g., [[(word1, tag1), (word2, tag2)], [(word3, tag3), (word4, tag4)]]
    '''
    init_prob, emit_prob, trans_prob = get_probs(train)
    
    predicts = []
    
    for sen in range(len(test)):
        sentence=test[sen]
        length = len(sentence)
        log_prob = {}
        predict_tag_seq = {}
        # init log prob
        for t in emit_prob:
            if t in init_prob:
                log_prob[t] = log(init_prob[t])
            else:
                log_prob[t] = log(epsilon_for_pt)
            predict_tag_seq[t] = []

        # forward steps to calculate log probabilililililililities for sentence
        for i in range(length):
            log_prob, predict_tag_seq = viterbi_stepforward(i, sentence[i], log_prob, predict_tag_seq, emit_prob,trans_prob)
            
        # TODO:(III) 
        # according to the storage of probabilities and sequences, get the final prediction.
        
        # Determine the tag with the highest log probability
        predicted_tags = predict_tag_seq[max((value, key) for key, value in log_prob.items())[1]]
        word_tag_pairs = [(word, sel_tag) for word, sel_tag in zip(sentence, predicted_tags)]
        predicts.append(word_tag_pairs)

    return predicts