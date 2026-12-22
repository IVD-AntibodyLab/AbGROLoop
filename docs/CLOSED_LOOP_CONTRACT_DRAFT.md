# Closed-loop contract draft

- SelAbGen produces user-configured candidate counts.
- ACRRank compares candidates only inside one antigen-specific ranking group.
- AbRankLift proposes legal mutations; ACRRank performs the strict parent-versus-mutant gate.
- AbRankLift's frozen internal call has at most two rounds and top-64 mutation proposals per round.
- AbGROLoop may repeat an outer optimize/rerank cycle N times, with every level recorded explicitly.
- Final retention may support both final-round top fraction and persistent top-fraction criteria.
- Every run must record input/model/code hashes, seeds, parameters, failures, and full lineage.
