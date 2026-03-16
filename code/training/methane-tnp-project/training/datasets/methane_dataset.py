class MethaneDataset:
    def __init__(self, chamber_data_path: str, tem_data_path: str, transform=None):
        self.chamber_data_path = chamber_data_path
        self.tem_data_path = tem_data_path
        self.transform = transform
        self.chamber_data = self.load_chamber_data()
        self.tem_data = self.load_tem_data()

    def load_chamber_data(self):
        # Implement loading logic for chamber dataset
        # This could involve reading CSV files, JSON, or other formats
        chamber_data = ...  # Load your chamber data here
        return chamber_data

    def load_tem_data(self):
        # Implement loading logic for TEM dataset
        tem_data = ...  # Load your TEM data here
        return tem_data

    def preprocess_data(self):
        # Implement preprocessing logic for both datasets
        # This could include normalization, handling missing values, etc.
        if self.transform:
            self.chamber_data = self.transform(self.chamber_data)
            self.tem_data = self.transform(self.tem_data)

    def __len__(self):
        # Return the total number of samples in the dataset
        return max(len(self.chamber_data), len(self.tem_data))

    def __getitem__(self, idx):
        # Return a sample from the dataset
        chamber_sample = self.chamber_data[idx]
        tem_sample = self.tem_data[idx]
        return chamber_sample, tem_sample