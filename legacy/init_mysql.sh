#!/bin/bash
sudo apt update && sudo apt install mysql-server -y
sudo service mysql start
sudo mysql -u root <<EOF
CREATE DATABASE IF NOT EXISTS skin;
USE skin;
CREATE TABLE IF NOT EXISTS skin (
    id INT AUTO_INCREMENT PRIMARY KEY,
    Name VARCHAR(255),
    Email VARCHAR(255),
    Password VARCHAR(255)
);
EOF
