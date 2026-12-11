from pathlib import Path

import torch
from torch.utils.data import Dataset, DataLoader

from PIL import Image

import pandas as pd

from .image_preprocessing import load_dicom, normalize_image, resize_image
from .transforms import train_transform, validation_transform, test_transform


class POLCOVIDDataset(Dataset):

    def __init__(
        self,
        dataframe,
        transform=None,
        metadata_columns=None
    ):
        self.dataframe = dataframe.reset_index(drop=True)
        self.transform = transform
        self.metadata_columns = metadata_columns or []

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, index):

        row = self.dataframe.iloc[index]

        image_path = row["image_path"]
        image_path = str(image_path)

        if image_path.lower().endswith(".dcm"):

            image = load_dicom(image_path)
            image = normalize_image(image)
            image = resize_image(image)

            image = Image.fromarray(
                (image * 255).astype("uint8")
            )

        else:

            image = Image.open(
                image_path
            ).convert("L")

        image = image.convert("L")

        if self.transform:
            image = self.transform(image)

        metadata = row[
            self.metadata_columns
        ].values.astype("float32")

        metadata = torch.tensor(
            metadata,
            dtype=torch.float32
        )

        label = int(
            row["class_id"]
        )

        return image, metadata, label


def prepare_metadata(
    train_df,
    validation_df,
    test_df
):

    categorical_columns = [
        "sex",
        "smoke"
    ]

    numerical_columns = [
        "age",
        "smoke_packyears"
    ]

    missing_columns = [
        "age_missing",
        "sex_missing",
        "smoke_missing",
        "smoke_packyears_missing",
        "subtype_missing",
        "hospital_missing"
    ]

    train_df = train_df.copy()
    validation_df = validation_df.copy()
    test_df = test_df.copy()

    for df in [
        train_df,
        validation_df,
        test_df
    ]:

        for column in categorical_columns:

            df[column] = (
                df[column]
                .fillna("Unknown")
                .astype(str)
            )

        for column in numerical_columns:

            df[column] = pd.to_numeric(
                df[column],
                errors="coerce"
            )

        for column in missing_columns:

            if column not in df.columns:
                df[column] = 0

    for column in numerical_columns:

        mean = train_df[column].mean()
        std = train_df[column].std()

        if pd.isna(mean):
            mean = 0.0

        if pd.isna(std) or std == 0:
            std = 1.0

        train_df[column] = (
            train_df[column]
            .fillna(mean)
        )

        validation_df[column] = (
            validation_df[column]
            .fillna(mean)
        )

        test_df[column] = (
            test_df[column]
            .fillna(mean)
        )

        train_df[column] = (
            train_df[column] - mean
        ) / std

        validation_df[column] = (
            validation_df[column] - mean
        ) / std

        test_df[column] = (
            test_df[column] - mean
        ) / std

    metadata_columns = []

    for column in categorical_columns:

        categories = sorted(
            train_df[column]
            .astype(str)
            .unique()
        )

        for category in categories:

            encoded_column = (
                f"{column}_{category}"
            )

            train_df[encoded_column] = (
                train_df[column] == category
            ).astype("float32")

            validation_df[encoded_column] = (
                validation_df[column] == category
            ).astype("float32")

            test_df[encoded_column] = (
                test_df[column] == category
            ).astype("float32")

            metadata_columns.append(
                encoded_column
            )

    metadata_columns.extend(
        numerical_columns
    )

    metadata_columns.extend(
        missing_columns
    )

    columns_to_keep = [
        *metadata_columns,
        "image_path",
        "class_id"
    ]

    train_df = train_df[
        columns_to_keep
    ]

    validation_df = validation_df[
        columns_to_keep
    ]

    test_df = test_df[
        columns_to_keep
    ]

    return (
        train_df,
        validation_df,
        test_df,
        metadata_columns
    )


def create_dataloaders(
    train_path,
    validation_path,
    test_path,
    batch_size=32,
    num_workers=0
):

    train_df = pd.read_csv(
        train_path
    )

    validation_df = pd.read_csv(
        validation_path
    )

    test_df = pd.read_csv(
        test_path
    )

    (
        train_df,
        validation_df,
        test_df,
        metadata_columns
    ) = prepare_metadata(
        train_df,
        validation_df,
        test_df
    )

    train_dataset = POLCOVIDDataset(
        train_df,
        transform=train_transform,
        metadata_columns=metadata_columns
    )

    validation_dataset = POLCOVIDDataset(
        validation_df,
        transform=validation_transform,
        metadata_columns=metadata_columns
    )

    test_dataset = POLCOVIDDataset(
        test_df,
        transform=test_transform,
        metadata_columns=metadata_columns
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available()
    )

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available()
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available()
    )

    return (
        train_loader,
        validation_loader,
        test_loader,
        len(metadata_columns)
    )