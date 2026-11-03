# Data sources

The experiments use two public fraud benchmarks. Raw data are **not**
redistributed in this package; download them from the original sources
and place them under `data/`.

## YelpChi

- Source: ODDS (Outlier Detection Data Sets), Stony Brook University.
- File: `YelpChi.mat`.
- Content: 45,954 review nodes, 32 behavioral features, labels from
  Yelp's production spam filter, three relation graphs
  (`net_rur`, `net_rsr`, `net_rtr`) and a homophily graph (`homo`).
- Reference: Rayana and Akoglu, KDD 2015; Dou et al., CIKM 2020.

## FraudAmazon

- Source: UCSD Amazon review data collection (Musical Instruments
  subset), processed as in Dou et al. (2020) and Liu et al. (2021).
- File: `Amazon.mat`.
- Content: 11,944 user nodes, 25 behavioral features, three relation
  graphs (`net_upu`, `net_usu`, `net_uvu`).
- Reference: Dou et al., CIKM 2020; Liu et al., WWW 2021.

## Labels

Both benchmarks provide **proxy labels** (platform filter output or
helpfulness-vote thresholds), not adjudicated fraud. The manuscript
states all results relative to these proxies.

## License

The datasets remain under the terms of their original distributors.
Check the ODDS and UCSD pages before redistributing any processed copy.
