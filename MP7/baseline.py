"""
Part 1: Simple baseline that only uses word statistics to predict tags
"""

def baseline(train, test):
    '''
    input:  training data (list of sentences, with tags on the words). E.g.,  [[(word1, tag1), (word2, tag2)], [(word3, tag3), (word4, tag4)]]
            test data (list of sentences, no tags on the words). E.g.,  [[word1, word2], [word3, word4]]
    output: list of sentences, each sentence is a list of (word,tag) pairs.
            E.g., [[(word1, tag1), (word2, tag2)], [(word3, tag3), (word4, tag4)]]
    '''
    # init dicts for word-tag count
    word_tag_count = {}
    tag_total = {}

    # fill word_tag_count & tag_total w/ training data
    for sentence in train:
        for word,tag in sentence:
            
            # check if word is in word_tag_count & init otherwise
            if word not in word_tag_count:
                word_tag_count[word] = {}
            # for each tag in word's dict incr count
            word_tag_count[word][tag] = word_tag_count[word].get(tag, 0) + 1

            # incr tag total
            tag_total[tag] = tag_total.get(tag, 0) + 1

    # calc the most freq tag for each word
    most_freq_tags = {word: max(tags, key=tags.get) for word, tags in word_tag_count.items()}
    max_tag = max(tag_total, key=tag_total.get)

    # prediction tags for the test
    predictions = []
    # predicts tags for test sentences using the most freq tags(default sets the max_tag)
    for sentence in test:
        predictions.append([(word, most_freq_tags.get(word, max_tag)) for word in sentence])

    return predictions