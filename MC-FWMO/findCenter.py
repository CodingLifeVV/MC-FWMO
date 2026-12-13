import numpy as np

import constants


def distance(x, y, p_norm=2):
    return np.sum(np.abs(x - y) ** p_norm) ** (1 / p_norm)

class findCenter:
    def __init__(self,X,y,p_norm):
        self.X=X
        self.y=y
        self.p_norm=p_norm

    def meanCenterGbell(self):
        X = self.X
        y = self.y
        classes = np.unique(y)
        sizes = np.array([sum(y == c) for c in classes])
        indices = np.argsort(sizes)[::-1]
        classes = classes[indices]
        observations = {c: X[y == c] for c in classes}

        X, y = self._unpack_observations(observations)
        center = np.zeros((len(classes), X.shape[1]))
        u = np.zeros((len(classes), X.shape[0]))  # Initialize the membership matrix for every sample-class pair.
        d = np.zeros((len(classes), X.shape[0]))  # Initialize the distance matrix from samples to class centers.
        p_norm = self.p_norm

        for j in range(X.shape[0]):  # Iterate over samples; j is the sample index.
            sample_class = y[j]  # Class label of sample j.
            sample_class_size = sizes[classes == sample_class]

            for i in range(len(classes)):  
                ''' the center of class i '''
                current_class = classes[i]
                center[i] = observations[current_class].mean(axis=0)  # Center of the current class.

                if sizes[i] < sample_class_size:
                    cutoff = sizes[i] / sample_class_size
                else:
                    cutoff = 1

                d[i, j] = cutoff / (1 + (distance(center[i], X[j], p_norm=p_norm) / constants.a)  ** (2 * constants.r))

            for k in range(len(classes)):
                #u[k, j] = 1 / ((d[k, j] / d[:, j]).sum())
                u[k, j] = (d[k, j] / d[:, j]).sum()

        center_dict = dict(zip(classes, center))

        return center_dict, u, d, X, y, classes

    def meanCenter(self):
        X=self.X
        y=self.y
        classes = np.unique(y)
        sizes = np.array([sum(y == c) for c in classes])
        indices = np.argsort(sizes)[::-1]
        classes = classes[indices]
        observations = {c: X[y == c] for c in classes}

        X,y= self._unpack_observations(observations)
        center=np.zeros((len(classes),X.shape[1]))
        u = np.zeros((len(classes), X.shape[0]))
        d = np.zeros((len(classes), X.shape[0]))
        p_norm = self.p_norm

        a_j = np.array(
            [np.mean(np.linalg.norm(observations[c] - observations[c].mean(axis=0), axis=1)) for c in classes])

        for j in range(X.shape[0]): # Iterate over samples; j is the sample index.
            for i in range(len(classes)): # Iterate over classes; i is the class index.
                ''' the center of class i '''
                current_class = classes[i]
                center[i] = observations[current_class].mean(axis=0) # Center of the current class.
                d[i, j] = 1 + (distance(center[i], X[j], p_norm=p_norm) ** (2*constants.r)) / constants.a

            for k in range(len(classes)):
                u[k,j]=1/((d[k,j]/d[:,j]).sum())


        center_dict=dict(zip(classes,center))

        return center_dict, u, d, X,y,classes



    @staticmethod
    def _unpack_observations(observations):
        unpacked_points = []
        unpacked_labels = []

        for cls in observations.keys():
            if len(observations[cls]) > 0:
                unpacked_points.append(observations[cls])
                unpacked_labels.append(np.tile([cls], len(observations[cls])))

        unpacked_points = np.concatenate(unpacked_points)
        unpacked_labels = np.concatenate(unpacked_labels)

        return unpacked_points, unpacked_labels


