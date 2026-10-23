import numpy


class PredictionRejector:

    def __init__(self, perc: float = 0.1, alr: float = 0.01, asc:bool = True):
        """
        perc has precedence over alr. If both are none, a perc=10% is assumed
        :param perc:
        :param alr:
        """
        if perc is not None and perc > 0:
            self.perc = perc
            self.alr = None
        elif alr is not None and alr > 0:
            self.perc = None
            self.alr = alr
        else:
            # Means dummy (never reject)
            self.perc = None
            self.alr = 1
        self.asc = asc
        self.thr = None

    def fit(self, pred, true, conf):
        """
        Trains the rejector
        :param pred: predictions (labels)
        :param true: true labels
        :param conf: float confidence associated to predictions
        :return:
        """
        if self.perc is not None:
            sorted_confs = numpy.sort(conf)
            self.thr = numpy.quantile(sorted_confs, self.perc) if self.asc else numpy.quantile(sorted_confs, 1-self.perc)
        elif self.alr is not None:
            misc_conf = numpy.unique(numpy.where(pred != true, conf, 0))
            misc_conf = numpy.sort(misc_conf) if self.asc else -numpy.sort(-misc_conf)
            self.thr = 0 if self.asc else 1
            error = numpy.average(pred != true)
            while error > self.alr and len(misc_conf) > 0:
                self.thr, misc_conf = misc_conf[0], misc_conf[1:]
                rej_mask = numpy.asarray(conf < self.thr if self.asc else conf > self.thr)
                pred_withReject = numpy.where(rej_mask == True, None, pred)
                error = 0
                for i in range(0, len(pred)):
                    if pred_withReject[i] is not None and pred_withReject[i] != true[i]:
                        error += 1
                error = error / len(pred)
        else:
            self.thr = self.thr = -1 if self.asc else 1000

    def reject(self, conf: numpy.ndarray):
        """
        Returns an array with 0 = no reject, 1 = reject
        :param conf: the confidence value to apply threshold on
        :return: ndarray
        """
        rejects = conf < self.thr if self.asc else conf > self.thr
        return 1*rejects
