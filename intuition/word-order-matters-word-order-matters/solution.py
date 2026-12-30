import math

def position_tag(position, length):
    # position: where the word is (0 = the first word)
    # length: how many words the sentence has
    # return a list of numbers (at most 16) to add to that word
    return [
        math.sin(position / (10e4)**(2*i/16)) if i % 2 == 0
    else math.cos(position / (10e4)**(2*(i-1)/16))
        for i in range(16)]