# UCI 432 topic-level replication

L. Torgo and N. Moniz (2018), [News Popularity in Multiple Social Media Platforms](https://doi.org/10.24432/C5H029), UCI Machine Learning Repository. Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We transform the publication records into topic counts and hashed lexical features. See the [dataset entry and accompanying paper](https://archive.ics.uci.edu/dataset/432/news+popularity+in+multiple+social+media+platforms).

Run `python news.py`. The program downloads and verifies the complete official archive, or checks a supplied local copy via `--archive`. It reads only PublishDate, Topic, Title, and Headline. It ignores platform feedback, sentiment columns and the archive's final popularity fields. Publication timestamps are used as wall-clock values. Collection dates and publication dates can differ.

The analysis counts records in 2-hour bins from 2015-11-11 through 2016-07-06 inclusive. This removes partial boundary days and out-of-period timestamps. It retains 91,747 of 93,239 rows on four topics across 2,868 bins. Within an article, word unigrams and bigrams have binary weights after hashing into 2,048 dimensions. We sum over articles and normalize each bin. Empty bins have zero vectors. This experiment tests forecast transfer across topics, with no independent anomaly labels.
