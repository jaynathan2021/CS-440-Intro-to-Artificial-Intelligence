"""
Part 3: Here you should improve viterbi to use better laplace smoothing for unseen words
This should do better than baseline and your first implementation of viterbi, especially on unseen words
Most of the code in this file is the same as that in viterbi_1.py
"""

import math
from collections import defaultdict, Counter
from math import log

# Note: remember to use these two elements when you find a probability is 0 in the training data.
epsilon_for_pt = 1e-5
emit_epsilon = 1e-5  # exact setting seems to have little or no effect
unseen_epsilon = 1e-4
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
    
    total_tags_2 = 0

    # go through each sentence
    for sentence in sentences:
        # clear prev tag after a sentence
        prev_tag = None

        # in each sentence look at word-tag association
        for word, tag in sentence:
            # at start of sentence count init tags
            if prev_tag is None:
                init_prob[tag] += 1
                total_tags_2 += 1
            # count tag bigrams for trans probs
            else:
                trans_prob[prev_tag][tag] += 1

            # count emissions
            emit_prob[tag][word] += 1
            # set previous tag to curr tag
            prev_tag = tag

    # turn init count into prob
    for tag, count in init_prob.items():
        init_prob[tag] = init_prob[tag] / total_tags_2

    # turn emission count into prob
    for tag, words in emit_prob.items():
        n, v = 0, 0
        for word, count in words.items():
            n += count
            v += 1
        for word, count in words.items():
            emit_prob[tag][word] = (emit_prob[tag][word] + emit_epsilon) / (n + emit_epsilon * (v + 1))
        emit_prob[tag]["unk"] = (emit_epsilon) / (n + emit_epsilon * (v + 1))
    
    # turn tag bigram count into transition prob
    for prev_tag, cur_tags in trans_prob.items():
        n, v = 0, 0
        for cur_tag, count in cur_tags.items():
            n += count
            v += 1
        
        for cur_tag, count in cur_tags.items():
            trans_prob[prev_tag][cur_tag] = (trans_prob[prev_tag][cur_tag] + emit_epsilon) / (n + emit_epsilon * (v + 1))
    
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
    if i == 0:
        for tag in emit_prob.keys():
            # set emission prob for the word with the given tag
            em_prob = emit_prob[tag].get(word, log(emit_epsilon))  
                
            # combine with the initial probability (if available, else use epsilon)
            # log_prob[tag] = prev_prob.get(tag, log(epsilon_for_pt)) + em_prob
            log_prob[tag] = em_prob
            predict_tag_seq[tag] = [tag]
    else:
        # for every other position not at the start
        for tag in emit_prob.keys():
            max_prob = -1e20
            best_prev_tag = None
            
            for prev_tag in prev_prob.keys():
                # find probability with transition
                prob = 0
                if word in emit_prob[tag]:
                    trans_prob_val = log(trans_prob[prev_tag].get(tag, (emit_epsilon)))
                    prob += prev_prob[prev_tag] + trans_prob_val
                    
                    # set emission probability
                    em_prob = log(emit_prob[tag].get(word, (emit_prob[tag][word])))
                    prob += em_prob

                # update if current tag is most probably
                else:
                    trans_prob_val = log(trans_prob[prev_tag].get(tag, (emit_epsilon)))
                    prob += prev_prob[prev_tag] + trans_prob_val

                    # set emission probability
                    em_prob = log(emit_prob[tag].get("unk", (unseen_epsilon)))
                    prob += em_prob

                if prob > max_prob:
                    max_prob = prob
                    best_prev_tag = prev_tag
            
            # setting our predicted tag, with max tag 
            log_prob[tag] = max_prob
            if best_prev_tag is None:
                predict_tag_seq[tag] = [tag]
            else:
                predict_tag_seq[tag] = prev_predict_tag_seq[best_prev_tag] + [tag]
                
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
        
         # identify the most probable final tag for the sentence
        final_tag = max(log_prob, key=log_prob.get)
        sentence_tag = predict_tag_seq[final_tag]
        
        # store the word, tag pairs
        predicts.append([(sentence[i], sentence_tag[i]) for i in range(len(sentence))])

    return predicts

def hapax_training(sentences):
    # get initial, emission, and transition prob from the sentences
    init_prob, emit_prob, trans_prob = training(sentences)
    # get our hapax tag probability from given sentences
    # hapax_tag_prob = get_hapax_tag_prob(sentences)

    word_counts = defaultdict(lambda: 0)
    hapax_tags = defaultdict(lambda: 0)

    for sentence in sentences:
        for word, tag in sentence:
            word_counts[word] += 1

    for word, index in word_counts.items(): 
        if index == 1: 
            for sel_tag in emit_prob: 
                if word in emit_prob[sel_tag]:
                    hapax_tags[sel_tag] += 1

    
    total_hapax = sum(hapax_tags.values())
    for tag in hapax_tags:
        hapax_tags[tag] /= total_hapax

    # go through each word in the emission tag's word list
    for tag in emit_prob:
        # getting total tag count, and amount of not seen words
        tag_count = sum(emit_prob[tag].values())
        new_words = len(emit_prob[tag])
        
        # find the laplace const alpha for current tag
        alpha_scale_factor = 1.2  # Experiment with this value
        alpha = emit_epsilon * hapax_tags.get(tag, emit_epsilon)

        # change each word's prob w/ alpha
        for word in emit_prob[tag]:
            emit_prob[tag][word] = (emit_prob[tag][word] + alpha) / (tag_count + alpha * (new_words + 1))
            
        # update prob for unseen words for tag
        emit_prob[tag]["unk"] = alpha / (tag_count + alpha * (new_words + 1))

    return init_prob, emit_prob, trans_prob

def viterbi_2(train, test):
    '''
    input:  training data (list of sentences, with tags on the words). E.g.,  [[(word1, tag1), (word2, tag2)], [(word3, tag3), (word4, tag4)]]
            test data (list of sentences, no tags on the words). E.g.,  [[word1, word2], [word3, word4]]
    output: list of sentences, each sentence is a list of (word,tag) pairs.
            E.g., [[(word1, tag1), (word2, tag2)], [(word3, tag3), (word4, tag4)]]
    '''
    
    return viterbi_1(train, test, get_probs=hapax_training)
    
def extract_prefix(word):
    """ 
    Extracts a prefix from a given word. 
    :param word: Input word.
    :return: The prefix or 'unk' if no prefix is found.
    """
    #list of prefixes:
    prefixes = ["anti", "auto", "de", "dis", "down", "extra", "hyper", "inter", "mega", "mid", "mis", "out", "semi", "re"]
    
    # check if word has prefix 
    for prefix in prefixes:
        if word.startswith(prefix):
            return prefix
    # otherwise return unk
    return "unk"

def extract_suffix(word):
    """ 
    Extracts a suffix from a given word. 
    :param word: Input word.
    :return: The suffix or 'unk' if no suffix is found.
    """
    #list of suffixes
    suffixes = ["ing", "al", "ly", "s", "ty", "ed", "ism", "ness", "or", "able", "dom", "er", "est"]
    #check if word has suffix
    for suffix in suffixes:
        if word.endswith(suffix):
            return suffix
    # if not return unk
    return "unk"

def prefix_suffix_hapax_training(sentences):
    # get initial, emission, and transition prob from the sentences
    init_prob, emit_prob, trans_prob = training(sentences)
    word_counts = defaultdict(lambda: 0)
    hapax_tags = defaultdict(lambda: 0)
    
    # counting all words
    for sentence in sentences:
        for word, tag in sentence:
            word_counts[word] += 1
    
    # counting all hapax words 
    for word, index in word_counts.items(): 
        if index == 1: 
            prefix = extract_prefix(word)  
            suffix = extract_suffix(word)  
            for sel_tag in emit_prob: 
                if word in emit_prob[sel_tag]:
                    hapax_tags[(prefix, suffix, sel_tag)] += 1 
    
    total_hapax = sum(hapax_tags.values())
    for (prefix, suffix, tag) in hapax_tags:
        hapax_tags[(prefix, suffix, tag)] /= total_hapax

    # change emission prob
    for tag in emit_prob:
        tag_count = sum(emit_prob[tag].values())
        new_words = len(emit_prob[tag])
        
        for word in emit_prob[tag]:
            prefix = extract_prefix(word)
            suffix = extract_suffix(word)  
            alpha = emit_epsilon * hapax_tags.get((prefix, suffix, tag), emit_epsilon)
            
            # adjust the probs
            if word in emit_prob[tag]:
                emit_prob[tag][word] = (emit_prob[tag][word] + alpha) / (tag_count + alpha * (new_words + 1))
            else:
                emit_prob[tag][word] = alpha / (tag_count + alpha * (new_words + 1))

    return init_prob, emit_prob, trans_prob


def viterbi_3(train, test):
    '''
    Improved Viterbi using morphological mapping of hapax and unseen words.
    '''
    return viterbi_1(train, test, get_probs=prefix_suffix_hapax_training)
