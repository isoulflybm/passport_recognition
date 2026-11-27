FROM php:8.3-fpm-alpine

RUN apk add --no-cache \
    nginx curl zip unzip git \
    libpng-dev libjpeg-turbo-dev freetype-dev \
    libzip-dev oniguruma-dev icu-dev postgresql-dev \
    && docker-php-ext-configure gd --with-freetype --with-jpeg \
    && docker-php-ext-install pdo_mysql pdo_pgsql mbstring gd zip intl opcache bcmath exif
