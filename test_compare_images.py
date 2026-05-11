import math
from PIL import Image
from compare_images import BWImageCompare, ImageCompare, FuzzyImageCompare


def _make_bw_image(width, height, fill=0):
    img = Image.new('L', (width, height), fill)
    return img


def _make_color_image(width, height, r=0, g=0, b=0):
    img = Image.new('RGB', (width, height), (r, g, b))
    return img


class TestBWImageCompare:

    def test_identical_images_mse_zero(self):
        img = _make_bw_image(10, 10, fill=128)
        cmp = BWImageCompare(img, img)
        assert cmp.mse == 0.0

    def test_identical_images_nrmsd_zero(self):
        img = _make_bw_image(10, 10, fill=128)
        cmp = BWImageCompare(img, img)
        assert cmp.nrmsd == 0.0

    def test_identical_images_psnr_raises_zero_division(self):
        img = _make_bw_image(10, 10, fill=128)
        cmp = BWImageCompare(img, img)
        try:
            _ = cmp.psnr
            assert False, "Expected ZeroDivisionError"
        except ZeroDivisionError:
            pass

    def test_identical_images_levenshtein_zero(self):
        img = _make_bw_image(10, 10, fill=128)
        cmp = BWImageCompare(img, img)
        assert cmp.levenshtein == 0.0

    def test_different_images_mse_positive(self):
        imga = _make_bw_image(10, 10, fill=0)
        imgb = _make_bw_image(10, 10, fill=255)
        cmp = BWImageCompare(imga, imgb)
        assert cmp.mse > 0.0

    def test_different_images_nrmsd_positive(self):
        imga = _make_bw_image(10, 10, fill=0)
        imgb = _make_bw_image(10, 10, fill=255)
        cmp = BWImageCompare(imga, imgb)
        assert cmp.nrmsd > 0.0

    def test_different_images_psnr_finite(self):
        imga = _make_bw_image(10, 10, fill=0)
        imgb = _make_bw_image(10, 10, fill=255)
        cmp = BWImageCompare(imga, imgb)
        assert not math.isinf(cmp.psnr)

    def test_different_images_levenshtein_positive(self):
        imga = _make_bw_image(10, 10, fill=0)
        imgb = _make_bw_image(10, 10, fill=255)
        cmp = BWImageCompare(imga, imgb)
        assert cmp.levenshtein > 0.0

    def test_maxsize_resizing(self):
        imga = _make_bw_image(200, 200, fill=128)
        imgb = _make_bw_image(200, 200, fill=128)
        cmp = BWImageCompare(imga, imgb, maxsize=32)
        assert cmp.x <= 32
        assert cmp.y <= 32

    def test_imga_int_returns_tuple(self):
        imga = _make_bw_image(4, 4, fill=50)
        imgb = _make_bw_image(4, 4, fill=100)
        cmp = BWImageCompare(imga, imgb)
        assert isinstance(cmp.imga_int, tuple)
        assert isinstance(cmp.imgb_int, tuple)

    def test_imga_int_length_matches_pixels(self):
        imga = _make_bw_image(8, 6, fill=50)
        imgb = _make_bw_image(8, 6, fill=100)
        cmp = BWImageCompare(imga, imgb)
        assert len(cmp.imga_int) == cmp.x * cmp.y

    def test_mse_highest_for_opposites(self):
        imga = _make_bw_image(10, 10, fill=0)
        imgb = _make_bw_image(10, 10, fill=255)
        cmp = BWImageCompare(imga, imgb)
        assert cmp.mse == 65025.0  # 255^2

    def test_nrmsd_equals_one_for_opposites(self):
        imga = _make_bw_image(10, 10, fill=0)
        imgb = _make_bw_image(10, 10, fill=255)
        cmp = BWImageCompare(imga, imgb)
        assert abs(cmp.nrmsd - 1.0) < 0.001

    def test_unequal_size_images_uses_minimum(self):
        imga = _make_bw_image(20, 30, fill=128)
        imgb = _make_bw_image(40, 10, fill=128)
        cmp = BWImageCompare(imga, imgb)
        assert cmp.x == 20
        assert cmp.y == 10


class TestImageCompare:

    def test_identical_color_images_mse_zero(self):
        img = _make_color_image(10, 10, r=128, g=64, b=200)
        cmp = ImageCompare(img, img)
        assert cmp.mse == 0.0

    def test_different_color_images_mse_positive(self):
        imga = _make_color_image(10, 10, r=0, g=0, b=0)
        imgb = _make_color_image(10, 10, r=255, g=255, b=255)
        cmp = ImageCompare(imga, imgb)
        assert cmp.mse > 0.0

    def test_color_images_levenshtein(self):
        imga = _make_color_image(10, 10, r=0, g=0, b=0)
        imgb = _make_color_image(10, 10, r=255, g=255, b=255)
        cmp = ImageCompare(imga, imgb)
        assert cmp.levenshtein > 0.0

    def test_color_images_nrmsd(self):
        imga = _make_color_image(10, 10, r=0, g=0, b=0)
        imgb = _make_color_image(10, 10, r=255, g=255, b=255)
        cmp = ImageCompare(imga, imgb)
        assert cmp.nrmsd > 0.0

    def test_color_img_int_combines_channels(self):
        imga = _make_color_image(2, 2, r=1, g=0, b=0)
        imgb = _make_color_image(2, 2, r=0, g=0, b=0)
        cmp = ImageCompare(imga, imgb)
        for val in cmp.imga_int:
            assert val == 1  # r=1 | (g=0 << 8) | (b=0 << 16)

    def test_identical_color_images_levenshtein_zero(self):
        img = _make_color_image(10, 10, r=128, g=64, b=200)
        cmp = ImageCompare(img, img)
        assert cmp.levenshtein == 0.0


class TestFuzzyImageCompare:

    def test_compare_returns_dict(self):
        imga = _make_color_image(10, 10, r=128, g=64, b=200)
        imgb = _make_color_image(10, 10, r=130, g=66, b=202)
        cmp = FuzzyImageCompare(imga, imgb)
        result = cmp.compare()
        assert isinstance(result, dict)
        assert 'levenshtein' in result
        assert 'nrmsd' in result
        assert 'psnr' in result

    def test_similarity_returns_float(self):
        imga = _make_color_image(10, 10, r=128, g=64, b=200)
        imgb = _make_color_image(10, 10, r=130, g=66, b=202)
        cmp = FuzzyImageCompare(imga, imgb)
        sim = cmp.similarity()
        assert isinstance(sim, float)

    def test_identical_images_similarity(self):
        img = _make_color_image(10, 10, r=128, g=64, b=200)
        cmp = FuzzyImageCompare(img, img)
        sim = cmp.similarity()
        assert sim == 100.0

    def test_compare_cached(self):
        imga = _make_color_image(10, 10, r=128, g=64, b=200)
        imgb = _make_color_image(10, 10, r=130, g=66, b=202)
        cmp = FuzzyImageCompare(imga, imgb)
        result1 = cmp.compare()
        result2 = cmp.compare()
        assert result1 is result2

    def test_similarity_for_different_images(self):
        imga = _make_color_image(10, 10, r=0, g=0, b=0)
        imgb = _make_color_image(10, 10, r=255, g=255, b=255)
        cmp = FuzzyImageCompare(imga, imgb)
        sim = cmp.similarity()
        assert isinstance(sim, float)

    def test_compare_values_between_zero_and_hundred(self):
        imga = _make_color_image(10, 10, r=128, g=64, b=200)
        imgb = _make_color_image(10, 10, r=130, g=66, b=202)
        cmp = FuzzyImageCompare(imga, imgb)
        result = cmp.compare()
        assert 0.0 <= result['levenshtein'] <= 100.0
        assert 0.0 <= result['nrmsd'] <= 100.0