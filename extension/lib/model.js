/**
 * Pure-JS model inference reading shared/model.json (XGBoost '<' split operator).
 * Owner: Member 4 (initial implementation by Member 2 for parity gate)
 * Inputs: 24-element float32 feature vector, model JSON | Outputs: { mlTier, probabilities, mlTierIndex }
 * Docs: docs/08-contracts.md (Section 3), docs/06-decisions.md (D11, D12)
 */
(function (root) {
  "use strict";

  function prepareModel(modelJson) {
    if (!modelJson || typeof modelJson !== "object") {
      throw new Error("Invalid model JSON: expected object.");
    }
    if (modelJson.model_type !== "xgboost" || modelJson.split_operator !== "<") {
      throw new Error(
        `Unsupported model_type/split_operator: ${modelJson.model_type} / ${modelJson.split_operator}`
      );
    }
    const nClasses = Number(modelJson.n_classes);
    const classes = Array.isArray(modelJson.classes) ? modelJson.classes.slice() : [];
    const baseScore = Array.isArray(modelJson.base_score)
      ? modelJson.base_score.map((v) => Number(v))
      : [];
    const treeInfo = Array.isArray(modelJson.tree_info)
      ? modelJson.tree_info.map((c) => Number(c))
      : [];
    const rawTrees = Array.isArray(modelJson.trees) ? modelJson.trees : [];

    if (classes.length !== nClasses || baseScore.length !== nClasses) {
      throw new Error("Model classes or base_score length mismatch with n_classes.");
    }
    if (treeInfo.length !== rawTrees.length) {
      throw new Error("Model tree_info length mismatch with trees length.");
    }

    const trees = rawTrees.map((t) => ({
      left: t.left,
      right: t.right,
      feat: t.feat,
      thresh: t.thresh.map((v) => Math.fround(v)),
      leaf: t.leaf,
    }));

    return {
      nClasses,
      classes,
      baseScore,
      treeInfo,
      trees,
      featureGroups: modelJson.feature_groups || {},
    };
  }

  function predictProba(featureVector, preparedModel) {
    const model =
      preparedModel && Array.isArray(preparedModel.trees) && Array.isArray(preparedModel.baseScore)
        ? preparedModel
        : prepareModel(preparedModel);

    const nClasses = model.nClasses;
    const margins = model.baseScore.slice();
    const trees = model.trees;
    const treeInfo = model.treeInfo;

    const fv = new Array(featureVector.length);
    for (let i = 0; i < featureVector.length; i++) {
      fv[i] = Math.fround(featureVector[i]);
    }

    for (let tIdx = 0; tIdx < trees.length; tIdx++) {
      const tree = trees[tIdx];
      const left = tree.left;
      const right = tree.right;
      const feat = tree.feat;
      const thresh = tree.thresh;
      const leaf = tree.leaf;

      let nid = 0;
      while (left[nid] !== -1) {
        if (fv[feat[nid]] < thresh[nid]) {
          nid = left[nid];
        } else {
          nid = right[nid];
        }
      }
      margins[treeInfo[tIdx]] += leaf[nid];
    }

    let mMax = margins[0];
    for (let c = 1; c < nClasses; c++) {
      if (margins[c] > mMax) {
        mMax = margins[c];
      }
    }

    const exps = new Array(nClasses);
    let sumExp = 0.0;
    for (let c = 0; c < nClasses; c++) {
      const e = Math.exp(margins[c] - mMax);
      exps[c] = e;
      sumExp += e;
    }

    const probs = new Array(nClasses);
    for (let c = 0; c < nClasses; c++) {
      probs[c] = exps[c] / sumExp;
    }
    return probs;
  }

  function predict(featureVector, preparedModel) {
    const model =
      preparedModel && Array.isArray(preparedModel.trees) && Array.isArray(preparedModel.baseScore)
        ? preparedModel
        : prepareModel(preparedModel);

    const probs = predictProba(featureVector, model);
    let bestIdx = 0;
    let bestProb = probs[0];
    for (let c = 1; c < model.nClasses; c++) {
      if (probs[c] > bestProb) {
        bestProb = probs[c];
        bestIdx = c;
      }
    }

    return {
      mlTier: model.classes[bestIdx],
      mlTierIndex: bestIdx,
      probabilities: probs,
    };
  }

  const CrackModel = {
    prepareModel,
    predictProba,
    predict,
  };

  if (typeof module !== "undefined" && module.exports) {
    module.exports = CrackModel;
  } else {
    root.CrackModel = CrackModel;
  }
})(typeof globalThis !== "undefined" ? globalThis : this);
